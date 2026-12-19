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

    def test_step3_triage_summary_total_units_detail_image_and_fix_counts(self):
        with tempfile.TemporaryDirectory(prefix="ag_s3_") as td:
            rd = Path(td)
            doubts_dir = rd / "step3_crops" / "doubts"
            ghost_dir = rd / "step3_crops" / "ghost"
            doubts_dir.mkdir(parents=True, exist_ok=True)
            ghost_dir.mkdir(parents=True, exist_ok=True)
            d_img = doubts_dir / "p001_u02_d1.png"
            g_img = ghost_dir / "p001_u02_ghost.png"
            d_img.write_bytes(b"png")
            g_img.write_bytes(b"png")

            # Simulate layout dict returned by skip_step3_review / apply_step3_unit_override
            # where top-level 'total_units' is omitted.
            layout = {
                "pages": [
                    {
                        "page_no": 1,
                        "units": [
                            {"unit_idx": 1, "unit_key": "p001_s01_u01", "doubts": []},
                            {
                                "unit_idx": 2,
                                "unit_key": "p001_s02_u01",
                                "ghost_file": "p001_u02_ghost.png",
                                "doubts": [
                                    {
                                        "kind": "corridor_ink",
                                        "severity": "critical",
                                        "detail_file": "p001_u02_d1.png",
                                    }
                                ],
                            },
                        ],
                    }
                ]
            }
            (rd / "step3_page_layout.json").write_text(json.dumps(layout), encoding="utf-8")

            tri = agent_step4_cli._summarize_step3_triage(rd, layout)
            self.assertEqual(tri["total_units"], 2)
            self.assertEqual(tri["critical_doubts"], 1)
            flagged = tri["pages"][0]["flagged_units"]
            self.assertEqual(len(flagged), 1)
            self.assertEqual(flagged[0]["doubts"][0]["detail_image"], str(d_img))

            # Verify cmd_step3_fix reports applied_overrides_count and preserves non-zero total_units
            cleaned_layout = {
                "pages": [
                    {
                        "page_no": 1,
                        "units": [
                            {"unit_idx": 1, "unit_key": "p001_s01_u01", "doubts": []},
                            {"unit_idx": 2, "unit_key": "p001_s02_u01", "doubts": []},
                        ],
                    }
                ]
            }
            patch_str = json.dumps({
                "unit_overrides": [{"page_no": 1, "unit_idx": 2, "c_top": 10}],
                "skip_false_positives": [{"page_no": 1, "unit_idx": 2}],
            })
            with (
                patch("app.score_cropper.apply_step3_unit_override", return_value=layout),
                patch("app.score_cropper.skip_step3_review", return_value=cleaned_layout),
            ):
                fix_res = agent_step4_cli.cmd_step3_fix(rd, patch_str)
            self.assertEqual(fix_res["total_units"], 2)
            self.assertEqual(fix_res["applied_unit_overrides"], 1)
            self.assertEqual(fix_res["applied_skip_false_positives"], 1)
            self.assertEqual(fix_res["applied_overrides_count"], 2)
            self.assertTrue(fix_res["proceed_to_step4"])

    def test_unclosed_octave_shift_warning_and_cross_window_auto_close(self):
        import xml.etree.ElementTree as ET
        from app.step4_omr.xml_compiler import build_musicxml

        with tempfile.TemporaryDirectory(prefix="ag_oct_") as td:
            rd = Path(td)
            (rd / "step3_page_layout.json").write_text("{}", encoding="utf-8")
            job = Step4UnitJob(
                unit_key="p001_s01_u01",
                layout_run_id="lay_oct",
                source_roster_revision=1,
                page_no=1,
                system_idx=1,
                unit_idx=1,
                unit_kind="grand_staff",
                staff_type="5-line",
                is_grand=True,
                is_unpitched=False,
                all_rest=False,
                label_zh="钢琴",
                canonical_instrument="Piano",
                players=["P01"],
                track_ids=["P01"],
                transposition_segments=[],
                staves=[
                    StaffPrior(staff_local_idx=1, staff_id=1, y0=0.0, y1=40.0, x0=0.0, x1=100.0, sp=10.0, clef="G2", key_fifths=4),
                    StaffPrior(staff_local_idx=2, staff_id=2, y0=60.0, y1=100.0, x0=0.0, x1=100.0, sp=10.0, clef="G2", key_fifths=4),
                ],
                clean_path=rd / "d.png",
                ghost_path=rd / "d.png",
                clean_bbox_px=[0, 0, 100, 100],
                ghost_bbox_px=[0, 0, 100, 100],
                roi_bbox_px=[0, 0, 100, 100],
                barline_xs=[0.0, 100.0],
                measure_boxes=[[0.0, 0.0, 100.0, 100.0]],
                global_m_start=4,
                global_m_end=4,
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
                        "unit_key": "p001_s01_u01",
                        "measures": [{"global_m": 4, "density": {"note_count": 2}}],
                        "reading_windows": [
                            {
                                "window_file": "w1.png",
                                "global_m_start": 4,
                                "global_m_end": 4,
                                "measures_in_window": [{"global_m": 4, "bar_in_system": 1}],
                            }
                        ],
                    }
                ]
            }
            (rd / "step4_omr").mkdir(parents=True, exist_ok=True)
            (rd / "step4_omr" / "step4a_copista.json").write_text(json.dumps(fake_s4a), encoding="utf-8")

            # 1) Unclosed 8va without exit_state continuation triggers explicit unclosed warning
            payload_unclosed = json.dumps({
                "measures": [
                    {
                        "global_m": 4,
                        "time_sig": "4/4",
                        "voices": [
                            {
                                "voice": 1,
                                "default_staff": 1,
                                "events": [
                                    {
                                        "kind": "note",
                                        "pitch": "C5",
                                        "type": "whole",
                                        "directions_before": [{"type": "octave_shift", "shift_type": "down", "size": 8}],
                                    }
                                ],
                            },
                            {"voice": 5, "default_staff": 2, "events": [{"kind": "note", "pitch": "E4", "type": "whole"}]},
                        ],
                    }
                ]
            })
            with patch.object(agent_step4_cli, "load_step4_jobs", return_value=({}, {}, [job])):
                r_unclosed = agent_step4_cli.cmd_save(rd, "p001_s01_u01", "w1.png", payload_unclosed)
            self.assertEqual(len(r_unclosed.get("unclosed_octave_shifts") or []), 1)
            self.assertTrue(any("UNCLOSED octave_shift" in msg for msg in (r_unclosed.get("octave_shift_check") or [])))

            # 2) Explicit exit_state.octave_shift suppresses unclosed warning
            payload_cont = json.dumps({
                "measures": json.loads(payload_unclosed)["measures"],
                "exit_state": {"octave_shift": {"staff": 1, "shift_type": "down"}},
            })
            with patch.object(agent_step4_cli, "load_step4_jobs", return_value=({}, {}, [job])):
                r_cont = agent_step4_cli.cmd_save(rd, "p001_s01_u01", "w1.png", payload_cont)
            self.assertFalse(r_cont.get("unclosed_octave_shifts"))

        # 3) Cross-window auto-close guard: M4 forgets stop, M5 has NO 8va -> M5 stays at written D4 (not D5!)
        stitched_bug = [
            {
                "unit_key": "p001_s02_u01",
                "track_ids": ["P01"],
                "measures": [
                    {
                        "global_m": 4,
                        "time_sig": "4/4",
                        "voices": [
                            {
                                "voice": 1,
                                "default_staff": 1,
                                "events": [
                                    {
                                        "kind": "note",
                                        "pitch": "C5",
                                        "type": "whole",
                                        "directions_before": [{"type": "octave_shift", "shift_type": "down", "size": 8}],
                                    }
                                ],
                            },
                            {"voice": 5, "default_staff": 2, "events": [{"kind": "note", "pitch": "E4", "type": "whole"}]},
                        ],
                    }
                ],
            },
            {
                "unit_key": "p001_s03_u01",
                "track_ids": ["P01"],
                "measures": [
                    {
                        "global_m": 5,
                        "time_sig": "4/4",
                        "voices": [
                            {"voice": 1, "default_staff": 1, "events": [{"kind": "note", "pitch": "D4", "type": "whole"}]},
                            {"voice": 5, "default_staff": 2, "events": [{"kind": "note", "pitch": "E4", "type": "whole"}]},
                        ],
                    }
                ],
            },
        ]
        win_meta_bug = {
            ("p001_s02_u01", 4): ("w_s2.png", {}, {}),
            ("p001_s03_u01", 5): ("w_s3.png", {}, {}),
        }
        closed = agent_step4_cli._guard_cross_window_octave_shifts(stitched_bug, win_meta_bug)
        self.assertEqual(len(closed), 1)
        self.assertEqual(closed[0]["opened_at_m"], 4)
        self.assertEqual(closed[0]["closed_before_m"], 5)

        xml_out, rep = build_musicxml({
            "metadata": {"title": "8va Guard", "part_name": "Piano"},
            "n_staves": 2,
            "staves": [{"clef": "G2", "key_fifths": 4}, {"clef": "G2", "key_fifths": 4}],
            "measures": stitched_bug[0]["measures"] + stitched_bug[1]["measures"],
        })
        self.assertEqual(rep["status"], "OK")
        root = ET.fromstring(xml_out)
        st1_octs = [int(n.findtext("pitch/octave")) for n in root.findall(".//note") if n.findtext("staff") == "1"]
        self.assertEqual(st1_octs, [6, 4])  # M4 C5->C6 under 8va; M5 D4 stays D4!

        # 4) Legitimate cross-system 8va (M3 starts with 8va header_directions) MUST NOT be closed prematurely
        stitched_legit = [
            {
                "unit_key": "p001_s01_u01",
                "track_ids": ["P01"],
                "measures": [
                    {
                        "global_m": 2,
                        "time_sig": "4/4",
                        "voices": [
                            {
                                "voice": 1,
                                "default_staff": 1,
                                "events": [
                                    {
                                        "kind": "note",
                                        "pitch": "C5",
                                        "type": "whole",
                                        "directions_before": [{"type": "octave_shift", "shift_type": "down", "size": 8}],
                                    }
                                ],
                            },
                            {"voice": 5, "default_staff": 2, "events": [{"kind": "note", "pitch": "E4", "type": "whole"}]},
                        ],
                    }
                ],
            },
            {
                "unit_key": "p001_s02_u01",
                "track_ids": ["P01"],
                "measures": [
                    {
                        "global_m": 3,
                        "time_sig": "4/4",
                        "header_directions": [{"type": "octave_shift", "shift_type": "down", "size": 8, "staff": 1}],
                        "voices": [
                            {
                                "voice": 1,
                                "default_staff": 1,
                                "events": [
                                    {
                                        "kind": "note",
                                        "pitch": "D5",
                                        "type": "whole",
                                        "directions_after": [{"type": "octave_shift", "shift_type": "stop", "size": 8}],
                                    }
                                ],
                            },
                            {"voice": 5, "default_staff": 2, "events": [{"kind": "note", "pitch": "E4", "type": "whole"}]},
                        ],
                    }
                ],
            },
        ]
        win_meta_legit = {
            ("p001_s01_u01", 2): ("w_s1.png", {}, {}),
            ("p001_s02_u01", 3): ("w_s2.png", {}, {}),
        }
        closed_legit = agent_step4_cli._guard_cross_window_octave_shifts(stitched_legit, win_meta_legit)
        self.assertEqual(closed_legit, [])

    def test_hallucinated_time_sig_guard_and_compile_unfixed_block(self):
        with tempfile.TemporaryDirectory(prefix="ag_meter_") as td:
            rd = Path(td)
            (rd / "step3_page_layout.json").write_text("{}", encoding="utf-8")
            job = Step4UnitJob(
                unit_key="p001_s01_u01",
                layout_run_id="lay_m",
                source_roster_revision=1,
                page_no=1,
                system_idx=1,
                unit_idx=1,
                unit_kind="single_staff",
                staff_type="5-line",
                is_grand=False,
                is_unpitched=False,
                all_rest=False,
                label_zh="钢琴",
                canonical_instrument="Piano",
                players=["P01"],
                track_ids=["P01"],
                transposition_segments=[],
                staves=[StaffPrior(staff_local_idx=1, staff_id=1, y0=0.0, y1=40.0, x0=0.0, x1=100.0, sp=10.0, clef="G2", key_fifths=0)],
                clean_path=rd / "d.png",
                ghost_path=rd / "d.png",
                clean_bbox_px=[0, 0, 100, 50],
                ghost_bbox_px=[0, 0, 100, 50],
                roi_bbox_px=[0, 0, 100, 50],
                barline_xs=[0.0, 50.0, 100.0],
                measure_boxes=[[0.0, 0.0, 50.0, 50.0], [50.0, 0.0, 100.0, 50.0]],
                global_m_start=1,
                global_m_end=2,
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
                        "unit_key": "p001_s01_u01",
                        "measures": [
                            {"global_m": 1, "density": {"note_count": 4}},
                            {"global_m": 2, "density": {"note_count": 4}},
                        ],
                        "reading_windows": [
                            {
                                "window_file": "w1.png",
                                "global_m_start": 1,
                                "global_m_end": 2,
                                "measures_in_window": [
                                    {"global_m": 1, "bar_in_system": 1},
                                    {"global_m": 2, "bar_in_system": 2},
                                ],
                            }
                        ],
                    }
                ]
            }
            (rd / "step4_omr").mkdir(parents=True, exist_ok=True)
            (rd / "step4_omr" / "step4a_copista.json").write_text(json.dumps(fake_s4a), encoding="utf-8")

            # Agent invents 6/4 on M2 AND still misses beats -> meter_issues + meter_change_check + needs_fix=True
            bad_payload = json.dumps({
                "measures": [
                    {"global_m": 1, "time_sig": "4/4", "voices": [{"voice": 1, "default_staff": 1, "events": [{"kind": "note", "pitch": "C4", "type": "whole"}]}]},
                    {"global_m": 2, "time_sig": "6/4", "voices": [{"voice": 1, "default_staff": 1, "events": [{"kind": "note", "pitch": "D4", "type": "half"}]}]},
                ]
            })
            with patch.object(agent_step4_cli, "load_step4_jobs", return_value=({}, {}, [job])):
                r1 = agent_step4_cli.cmd_save(rd, "p001_s01_u01", "w1.png", bad_payload)
            self.assertTrue(r1["needs_fix"])
            self.assertEqual(r1["save_attempt"], 1)
            self.assertEqual(len(r1["meter_issues"]), 1)
            self.assertEqual(len(r1.get("meter_change_check") or []), 1)

            # Compile refuses to proceed when a window has save_needs_fix=True on save_attempt=1
            with patch.object(agent_step4_cli, "load_step4_jobs", return_value=({}, {}, [job])):
                comp_blocked = agent_step4_cli.cmd_compile(rd)
            self.assertFalse(comp_blocked["ok"])
            self.assertTrue(comp_blocked["blocked_by_unfixed_windows"])
            self.assertEqual(comp_blocked["unfixed_windows_count"], 1)

            # After retrying (save_attempt=2), compile is no longer blocked by the 1st-attempt guard
            with patch.object(agent_step4_cli, "load_step4_jobs", return_value=({}, {}, [job])):
                r2 = agent_step4_cli.cmd_save(rd, "p001_s01_u01", "w1.png", bad_payload)
            self.assertEqual(r2["save_attempt"], 2)

    def test_parallel_rules_consistent_and_blind_client_vision_gate(self):
        p_h_std = agent_step4_cli.build_agent_handoff_prompt(Path(r"G:\dummy\run"), profile="standard")
        p_h_prec = agent_step4_cli.build_agent_handoff_prompt(Path(r"G:\dummy\run"), profile="precision")
        p_f_std = agent_step4_cli.build_agent_full_pipeline_prompt(pdf_hint=r"G:\a.pdf", profile="standard")
        p_f_prec = agent_step4_cli.build_agent_full_pipeline_prompt(pdf_hint=r"G:\a.pdf", profile="precision")

        skill_high = (agent_step4_cli.PROJECT_ROOT / "agent_skill" / "omr-step4-high" / "SKILL.md").read_text(encoding="utf-8")
        skill_prec = (agent_step4_cli.PROJECT_ROOT / "agent_skill" / "omr-step4-precision" / "SKILL.md").read_text(encoding="utf-8")

        for txt in (p_h_std, p_h_prec, p_f_std, p_f_prec, skill_high, skill_prec):
            self.assertIn("BLIND-CLIENT / NO-VISION EARLY STOP", txt)
            self.assertNotIn("WorkBuddy", txt)

        # Standard skill and prompt must agree on <= 3 / 4-8 / 9-20 / > 20 AND short-batch relay (8-10 windows/subagent)
        self.assertIn("pending_windows <= 3", skill_high)
        self.assertNotIn("pending_windows <= 12", skill_high)
        self.assertIn("8–10 windows per subagent", skill_high)
        self.assertIn("`<= 3`", p_h_std)
        self.assertIn("`<= 3`", p_f_std)
        self.assertIn("8-10 windows per subagent", p_h_std)
        self.assertIn("8-10 windows per subagent", p_f_std)

        # Precision skill and prompt must agree on <= 4 / 5-12 / > 12 (no legacy <= 12 contradiction)
        self.assertIn("pending_windows <= 4", skill_prec)
        self.assertNotIn("pending_windows <= 12", skill_prec)
        self.assertIn("`<= 4`", p_h_prec)
        self.assertIn("`<= 4`", p_f_prec)
        self.assertIn("relay batches until done", p_h_prec)
        self.assertIn("relay batches until done", p_f_prec)

    def test_step4a_worker_auto_selection(self):
        import os
        from app.step4_omr import copista_draft as cd

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NOTELENS_STEP4A_WORKERS", None)
            # Small jobs (<6 neural units) stay single-process to avoid spawn overhead
            self.assertEqual(cd._choose_step4a_workers(4), (1, 0))
            with patch("os.cpu_count", return_value=12), patch.object(cd, "_get_available_ram_gb", return_value=16.0):
                nw, th = cd._choose_step4a_workers(24)
                self.assertEqual(nw, 4)
                self.assertEqual(th, 3)
            # Low RAM caps worker count safely
            with patch("os.cpu_count", return_value=12), patch.object(cd, "_get_available_ram_gb", return_value=4.0):
                nw, th = cd._choose_step4a_workers(24)
                self.assertEqual(nw, 1)
                self.assertEqual(th, 0)
            # Explicit env override works
            with patch.dict(os.environ, {"NOTELENS_STEP4A_WORKERS": "1"}):
                self.assertEqual(cd._choose_step4a_workers(100), (1, 0))
            with patch.dict(os.environ, {"NOTELENS_STEP4A_WORKERS": "3"}), patch("os.cpu_count", return_value=12):
                self.assertEqual(cd._choose_step4a_workers(20), (3, 4))


if __name__ == "__main__":
    unittest.main()
