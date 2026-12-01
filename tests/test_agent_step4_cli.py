"""Unit tests for app.agent_step4_cli (universal desktop Agent Step 4 CLI)."""
from __future__ import annotations

import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from app import agent_step4_cli
from app.step4_omr.schema import StaffPrior, Step4UnitJob


class TestAgentStep4Cli(unittest.TestCase):
    def test_build_agent_handoff_prompt_universal(self):
        p = agent_step4_cli.build_agent_handoff_prompt(Path(r"G:\dummy\score_run"), pages="1-3")
        self.assertIn("app.agent_step4_cli prepare", p)
        self.assertIn("app.agent_step4_cli save", p)
        self.assertIn("app.agent_step4_cli compile", p)
        self.assertIn("SKILL.md", p)
        self.assertIn("step4_read_skill.md", p)
        self.assertIn('--pages "1-3"', p)
        # Should be universal, not locked to one single desktop app name
        self.assertNotIn("WorkBuddy", p)

    def test_build_agent_full_pipeline_prompt_zero_api(self):
        p_std = agent_step4_cli.build_agent_full_pipeline_prompt(
            pdf_hint=r"G:\scores\symphony.pdf", pages="1-5", enable_band=False, profile="standard", lang="en"
        )
        self.assertIn("app.agent_step4_cli step2-prepare", p_std)
        self.assertIn("app.agent_step4_cli step2-apply", p_std)
        self.assertIn("app.agent_step4_cli step3-slice", p_std)
        self.assertIn("app.agent_step4_cli step3-fix", p_std)
        self.assertIn("app.agent_step4_cli prepare", p_std)
        self.assertIn("app.agent_step4_cli compile", p_std)
        self.assertIn(r'"G:\scores\symphony.pdf"', p_std)
        self.assertIn('--pages "1-5"', p_std)
        self.assertIn("omr-step4-high", p_std)
        self.assertIn("Zero External API Key", p_std)
        self.assertIn("NON-SHEET-MUSIC EARLY STOP", p_std)
        self.assertIn("AT MOST 1 PASS", p_std)
        self.assertIn("web_ui_sync", p_std)
        self.assertIn("English", p_std)

        p_prec = agent_step4_cli.build_agent_full_pipeline_prompt(
            pdf_hint="", pages="", enable_band=True, profile="precision", lang="ja"
        )
        self.assertIn("app.agent_step4_cli step2-prepare", p_prec)
        self.assertIn("--profile precision", p_prec)
        self.assertIn("--band", p_prec)
        self.assertIn("omr-step4-precision", p_prec)
        self.assertIn("Japanese", p_prec)

    def test_concurrent_save_and_resume_status(self):
        with tempfile.TemporaryDirectory(prefix="ag_cli_") as td:
            rd = Path(td)
            (rd / "step3_page_layout.json").write_text("{}", encoding="utf-8")

            def _make_job(uk: str, pno: int) -> Step4UnitJob:
                return Step4UnitJob(
                    unit_key=uk,
                    layout_run_id="lay_1",
                    source_roster_revision=1,
                    page_no=pno,
                    system_idx=1,
                    unit_idx=1,
                    unit_kind="single_staff",
                    staff_type="5-line",
                    is_grand=False,
                    is_unpitched=False,
                    all_rest=False,
                    label_zh="小提琴",
                    canonical_instrument="Violin",
                    players=["P01"],
                    track_ids=["P01"],
                    transposition_segments=[],
                    staves=[StaffPrior(staff_local_idx=1, staff_id=1, y0=0.0, y1=40.0, x0=0.0, x1=100.0, sp=10.0, clef="G2", key_fifths=0)],
                    clean_path=rd / "d.png",
                    ghost_path=rd / "d.png",
                    clean_bbox_px=[0, 0, 100, 50],
                    ghost_bbox_px=[0, 0, 100, 50],
                    roi_bbox_px=[0, 0, 100, 50],
                    barline_xs=[0.0, 100.0],
                    measure_boxes=[[0.0, 0.0, 100.0, 50.0]],
                    global_m_start=pno,
                    global_m_end=pno,
                    windows=[],
                    time_signatures_prior=[{"bar_in_system": 1, "value": "4/4"}],
                    concert_key_fifths_prior=[],
                    tempos_prior=[],
                    rehearsal_marks_prior=[],
                    inline_changes=[],
                    doubts=[],
                    barline_trust="normal",
                    unit_trust="normal",
                )

            fake_s4a = {
                "units": [
                    {
                        "unit_key": f"p00{i}_s01_u01",
                        "measures": [{"global_m": i, "density": {"note_count": 4}}],
                        "reading_windows": [
                            {
                                "window_file": f"w{i}.png",
                                "global_m_start": i,
                                "global_m_end": i,
                                "measures_in_window": [{"global_m": i, "bar_in_system": 1}],
                            }
                        ],
                    }
                    for i in range(1, 5)
                ]
            }
            (rd / "step4_omr").mkdir(parents=True, exist_ok=True)
            (rd / "step4_omr" / "step4a_copista.json").write_text(json.dumps(fake_s4a), encoding="utf-8")

            # Write manifest for 4 windows (pages 1..4)
            tdir = rd / "step4_omr" / "agent_tasks"
            tdir.mkdir(parents=True, exist_ok=True)
            wdir = rd / "step4_omr" / "agent_windows"
            wdir.mkdir(parents=True, exist_ok=True)
            (tdir / "manifest.json").write_text(
                json.dumps({
                    "windows": [
                        {
                            "page_no": i,
                            "unit_key": f"p00{i}_s01_u01",
                            "window_file": f"w{i}.png",
                            "out_path": str(wdir / agent_step4_cli._win_fname(f"p00{i}_s01_u01", f"w{i}.png")),
                        }
                        for i in range(1, 5)
                    ]
                }),
                encoding="utf-8",
            )

            def _fake_load(rdir, *, unit_keys=None, **kw):
                uk = next(iter(unit_keys))
                pno = int(uk[1:4])
                return {}, {}, [_make_job(uk, pno)]

            with patch.object(agent_step4_cli, "load_step4_jobs", side_effect=_fake_load):
                def _save_one(i: int):
                    payload = json.dumps({
                        "measures": [
                            {
                                "global_m": i,
                                "time_sig": "4/4",
                                "voices": [{"voice": 1, "default_staff": 1, "events": [{"kind": "rest", "type": "whole"}]}],
                            }
                        ]
                    })
                    return agent_step4_cli.cmd_save(rd, f"p00{i}_s01_u01", f"w{i}.png", payload)

                # Save 3 of 4 in parallel -> status shows 3/4 done, 1 pending
                with ThreadPoolExecutor(max_workers=3) as ex:
                    res = list(ex.map(_save_one, (1, 2, 3)))
                for r in res:
                    self.assertTrue(r["ok"])
                    self.assertEqual(r["beat_issues"], [])
                st1 = agent_step4_cli.cmd_status(rd)
                self.assertEqual(st1["done_windows"], 3)
                self.assertEqual(st1["pending_windows"], 1)
                self.assertFalse(st1["ready_to_compile"])

                # Save final 4th window -> ready_to_compile == True
                _save_one(4)
                st2 = agent_step4_cli.cmd_status(rd)
                self.assertEqual(st2["done_windows"], 4)
                self.assertEqual(st2["pending_windows"], 0)
                self.assertTrue(st2["ready_to_compile"])


if __name__ == "__main__":
    unittest.main()
