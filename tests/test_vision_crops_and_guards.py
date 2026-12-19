import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from app.step4_omr.vision_crops import (
    TARGET_LEVEL_C_SP,
    build_whole_bar_c_sweep_ranges,
    crop_level_c_staff,
    load_symbol_ref_strip,
    locate_suspect_x_ranges_for_measure,
    render_level_d_corridor_sheets,
    render_overbeat_level_c_crop,
    render_r2_outer_ruler_on_crop,
    scan_articulation_ink_sentinel,
)


class TestVisionCropsCalibration(unittest.TestCase):
    def test_bundled_symbol_ref_strips_load_cleanly(self):
        for kind in ("rest", "articulation"):
            im = load_symbol_ref_strip(kind, 640)
            self.assertIsNotNone(im, f"Missing bundled reference strip for {kind}")
            self.assertEqual(im.width, 640)
            self.assertGreaterEqual(im.height, 140)

    def test_level_c_crop_hits_calibrated_sp_and_attaches_ref_strip(self):
        # Synthetic clean staff with sp=16px
        src = Image.new("RGB", (800, 300), (255, 255, 255))
        arr = np.array(src)
        for k in range(5):
            y = 100 + k * 16
            arr[y : y + 2, 40:760] = 0
        src = Image.fromarray(arr)

        plain_im, eff_sp = crop_level_c_staff(src, 180, 420, 100, 164, 16.0)
        self.assertGreaterEqual(eff_sp, 35.0)
        self.assertLessEqual(eff_sp, TARGET_LEVEL_C_SP + 2.0)

        ref_im, _ = crop_level_c_staff(
            src, 180, 420, 100, 164, 16.0, ref_kind="rest", header_text="M14 S1 复核"
        )
        self.assertGreaterEqual(ref_im.width, 600)
        self.assertGreater(ref_im.height, plain_im.height + 180)

    def test_tier1_localization_and_tier2_whole_bar_sweep(self):
        anchors = [
            {"staff": 1, "cx_clean": 100 + i * 25.0} for i in range(8)
        ] + [
            {"staff": 2, "cx_clean": 100 + i * 50.0} for i in range(4)
        ]
        # Inject a 16th rest + 3x32nd notes non-dyadic group (= 5/32) on staff 1
        saved_m = {
            "time_sig": "4/4",
            "voices": [{
                "voice": 1,
                "events": [
                    {"kind": "rest", "type": "16th"},
                    {"kind": "note", "type": "32nd"},
                    {"kind": "note", "type": "32nd"},
                    {"kind": "note", "type": "32nd", "beam": "end"},
                    {"kind": "note", "type": "quarter"},
                    {"kind": "note", "type": "quarter"},
                    {"kind": "note", "type": "quarter"},
                ],
            }],
        }
        suspects, high_conf = locate_suspect_x_ranges_for_measure(
            60.0, 360.0, 12.0, anchors, saved_m
        )
        self.assertTrue(high_conf)
        self.assertEqual(len(suspects), 1)
        self.assertTrue(suspects[0]["attach_rest_ref"])

        # Tier-2 whole-bar sweep covers 100% of bar width with overlap
        sweep = build_whole_bar_c_sweep_ranges(100.0, 900.0, 14.0, overlap_frac=0.25, max_tiles=4)
        self.assertGreaterEqual(len(sweep), 2)
        self.assertLessEqual(len(sweep), 4)
        self.assertLessEqual(sweep[0]["x0"], 100.0)
        self.assertGreaterEqual(sweep[-1]["x1"], 900.0)
        for k in range(len(sweep) - 1):
            self.assertGreater(sweep[k]["x1"], sweep[k + 1]["x0"])

    def test_r2_outer_ruler_adds_non_occluding_margins(self):
        base = Image.new("RGB", (600, 220), (255, 255, 255))
        rh = [(80 + i * 20, i) for i in range(20)]
        lh = [(100 + i * 60, i) for i in range(8)]
        ruled = render_r2_outer_ruler_on_crop(base, rh, lh, cx0=0.0, scale=1.0)
        self.assertEqual(ruled.width, 600)
        self.assertEqual(ruled.height, 220 + 34 + 30)

    def test_level_d_corridor_sheet_and_articulation_sentinel(self):
        arr = np.full((260, 640, 3), 255, dtype=np.uint8)
        # Draw 5 staff lines y=100..160 (sp=15)
        for k in range(5):
            arr[100 + k * 15 : 102 + k * 15, 20:620] = 0
        # Draw 3 isolated staccato dots right below staff at x=120, 200, 280
        note_xs = [120.0, 200.0, 280.0, 360.0]
        for nx in note_xs[:3]:
            xi = int(nx)
            arr[175:181, xi - 3 : xi + 3] = 0
        rep_x = scan_articulation_ink_sentinel(arr, 100.0, 160.0, 15.0, 40.0, 600.0, note_xs)
        self.assertIsNotNone(rep_x)
        self.assertGreater(rep_x, 100.0)
        self.assertLess(rep_x, 300.0)

        with tempfile.TemporaryDirectory() as td:
            src_p = Path(td) / "src.png"
            Image.fromarray(arr).save(src_p)
            sheets = render_level_d_corridor_sheets(
                [{
                    "id": "W1",
                    "kind": "hairpin",
                    "image_path": str(src_p),
                    "crop_box": (20, 165, 620, 240),
                    "label": "M14 below >",
                }],
                Path(td),
            )
            self.assertEqual(len(sheets), 1)
            self.assertTrue(Path(sheets[0]["path"]).is_file())

    def test_render_overbeat_level_c_crop_picks_beat1_or_tail_and_attaches_rest_ref(self):
        arr = np.full((300, 900, 3), 255, dtype=np.uint8)
        for k in range(5):
            arr[80 + k * 14 : 82 + k * 14, 40:860] = 0
        with tempfile.TemporaryDirectory() as td:
            src_p = Path(td) / "clean.png"
            Image.fromarray(arr).save(src_p)
            staves = [{"staff": 1, "sp": 14.0, "y0_clean": 80.0, "y1_clean": 136.0}]
            mboxes = [(40.0, 860.0)]
            # Uniform repeated anchors (like M15): Beat 1 wins tie + rest_ref attached
            anc_uniform = [{"staff": 1, "cx_clean": 60.0 + i * 95.0} for i in range(8)]
            rec1 = render_overbeat_level_c_crop(
                src_p, mboxes, 0.0, 0.0, 15, staves, anc_uniform, Path(td),
                unit_key="u1", gm=15, staff=1, over_q=1.25, has_rests=True,
            )
            self.assertIsNotNone(rec1)
            self.assertTrue(Path(rec1["path"]).is_file())
            self.assertTrue(rec1["has_rest_ref"])
            self.assertIn("前半首拍", rec1["label"])
            # Tail-heavy anchors (like M18 rapide): last quarter wins
            anc_tail = [{"staff": 1, "cx_clean": 100.0 + i * 100.0} for i in range(5)] + [
                {"staff": 1, "cx_clean": 650.0 + i * 25.0} for i in range(8)
            ]
            rec2 = render_overbeat_level_c_crop(
                src_p, mboxes, 0.0, 0.0, 18, staves, anc_tail, Path(td),
                unit_key="u2", gm=18, staff=1, over_q=0.375, has_rests=False,
            )
            self.assertIsNotNone(rec2)
            self.assertFalse(rec2["has_rest_ref"])
            self.assertIn("尾拍", rec2["label"])

    def test_spanner_apply_replaces_rough_octave_and_flags_endpoint_mismatch(self):
        import json
        from app.agent_step4_cli import cmd_spanner_apply

        with tempfile.TemporaryDirectory() as td:
            rd = Path(td)
            tdir = rd / "step4_omr" / "agent_tasks"
            wdir = rd / "step4_omr" / "agent_windows"
            tdir.mkdir(parents=True, exist_ok=True)
            wdir.mkdir(parents=True, exist_ok=True)

            # Create a saved window for M14 with rough Step 4a whole-bar 8va (0..19)
            evs = [{"kind": "note", "staff": 1, "pitch": "C#5", "type": "32nd"} for _ in range(20)]
            evs[0]["directions_before"] = [{"type": "octave_shift", "shift_type": "down", "size": 8, "staff": 1}]
            evs[19]["directions_after"] = [{"type": "octave_shift", "shift_type": "stop", "size": 8, "staff": 1}]
            win_p = wdir / "u1__m014.json"
            win_p.write_text(json.dumps({
                "unit_key": "u1",
                "window_file": "m014.json",
                "measures": [{"global_m": 14, "voices": [{"voice": 1, "default_staff": 1, "events": evs}]}],
            }), encoding="utf-8")

            # spanner_manifest says exact endpoint is 0 -> 10 (diff=9 > 2!)
            (tdir / "spanner_manifest.json").write_text(json.dumps({
                "plates": [{
                    "units": [{
                        "unit_key": "u1",
                        "octave_candidates": [{
                            "id": "O1", "unit_key": "u1", "label": "8va", "shift_type": "down",
                            "size": 8, "start_m": 14, "start_voice": 1, "start_idx": 0,
                            "stop_m": 14, "stop_voice": 1, "stop_idx": 10, "staff": 1,
                        }],
                    }]
                }]
            }), encoding="utf-8")

            # Round 1: model skips octave_shifts -> MUST detect octave_endpoint_mismatches & needs_spanner_retry=True
            p1 = tdir / "patch1.json"
            p1.write_text(json.dumps({"wedges": []}), encoding="utf-8")
            r1 = cmd_spanner_apply(rd, str(p1))
            self.assertTrue(r1.get("needs_spanner_retry"))
            self.assertTrue(r1.get("octave_endpoint_mismatches"))
            state_p = tdir / "spanner_apply_state.json"
            self.assertTrue(state_p.is_file())
            st1 = json.loads(state_p.read_text(encoding="utf-8"))
            self.assertTrue(st1["needs_spanner_retry"])
            self.assertEqual(st1["apply_count"], 1)

            # Round 2: model submits exact octave_shifts -> replaces rough 0..19 with exact 0..10 and clears mismatch!
            p2 = tdir / "patch2.json"
            p2.write_text(json.dumps({
                "octave_shifts": [{
                    "unit_key": "u1", "start_m": 14, "start_voice": 1, "start_idx": 0,
                    "stop_m": 14, "stop_voice": 1, "stop_idx": 10, "shift_type": "down", "size": 8, "staff": 1,
                }]
            }), encoding="utf-8")
            r2 = cmd_spanner_apply(rd, str(p2))
            self.assertEqual(r2["applied"]["octave_shifts"], 1)
            self.assertFalse(r2.get("octave_endpoint_mismatches"))
            self.assertFalse(r2.get("needs_spanner_retry"))
            saved_after = json.loads(win_p.read_text(encoding="utf-8"))
            evs_after = saved_after["measures"][0]["voices"][0]["events"]
            # Old wrong stop at idx 19 MUST be stripped, new exact stop at idx 10 MUST be present!
            self.assertFalse(evs_after[19].get("directions_after"))
            self.assertEqual(evs_after[10]["directions_after"][0]["shift_type"], "stop")

    def test_cross_window_octave_shift_auto_closes_before_rest_and_new_start(self):
        from app.agent_step4_cli import _guard_cross_window_octave_shifts

        # Repro Ravel Introduction et Allegro P01 M05 (8va + exit_state) -> M06 (whole rest) -> M10 (new 8va)
        m5 = {
            "global_m": 5,
            "voices": [{
                "voice": 1, "default_staff": 1,
                "events": [
                    {"kind": "note", "staff": 1, "pitch": "A5", "type": "32nd", "directions_before": [{"type": "octave_shift", "shift_type": "down", "size": 8, "staff": 1}]},
                    {"kind": "note", "staff": 1, "pitch": "A6", "type": "32nd"},
                ],
            }],
        }
        m6 = {
            "global_m": 6,
            "voices": [{"voice": 1, "default_staff": 1, "events": [{"kind": "measure_rest", "staff": 1}]}],
        }
        m10 = {
            "global_m": 10,
            "voices": [{
                "voice": 1, "default_staff": 1,
                "events": [
                    {"kind": "note", "staff": 2, "pitch": "A1", "type": "32nd"},
                    {"kind": "note", "staff": 1, "pitch": "C#4", "type": "32nd"},
                    {"kind": "note", "staff": 1, "pitch": "C#6", "type": "32nd", "directions_before": [{"type": "octave_shift", "shift_type": "down", "size": 8, "staff": 1}], "directions_after": [{"type": "octave_shift", "shift_type": "stop", "size": 8, "staff": 1}]},
                ],
            }],
        }
        units = [
            {"unit_key": "u1", "track_ids": ["t1"], "measures": [m5]},
            {"unit_key": "u2", "track_ids": ["t1"], "measures": [m6]},
            {"unit_key": "u3", "track_ids": ["t1"], "measures": [m10]},
        ]
        win_meta = {
            ("u1", 5): ("m5.png", {}, {"octave_shift": {"staff": 1, "shift_type": "down"}}),
            ("u2", 6): ("m6.png", {}, {}),
            ("u3", 10): ("m10.png", {}, {}),
        }
        closed = _guard_cross_window_octave_shifts(units, win_meta)
        self.assertEqual(len(closed), 1)
        self.assertEqual(closed[0]["opened_at_m"], 5)
        self.assertEqual(closed[0]["closed_before_m"], 6)
        self.assertEqual(closed[0]["reason"], "unclosed_octave_shift_before_rest_measure")
        self.assertEqual(m5["voices"][0]["events"][-1]["directions_after"][-1]["shift_type"], "stop")

        # Also verify Rule 2 (no rest in between, next bar starts a brand-new 8va directly)
        m5b = {
            "global_m": 5,
            "voices": [{
                "voice": 1, "default_staff": 1,
                "events": [{"kind": "note", "staff": 1, "pitch": "A5", "type": "quarter", "directions_before": [{"type": "octave_shift", "shift_type": "down", "size": 8, "staff": 1}]}],
            }],
        }
        m6b = {
            "global_m": 6,
            "voices": [{
                "voice": 1, "default_staff": 1,
                "events": [
                    {"kind": "note", "staff": 1, "pitch": "C4", "type": "quarter"},
                    {"kind": "note", "staff": 1, "pitch": "C6", "type": "quarter", "directions_before": [{"type": "octave_shift", "shift_type": "down", "size": 8, "staff": 1}], "directions_after": [{"type": "octave_shift", "shift_type": "stop", "size": 8, "staff": 1}]},
                ],
            }],
        }
        closed2 = _guard_cross_window_octave_shifts(
            [{"unit_key": "u1", "track_ids": ["t1"], "measures": [m5b]}, {"unit_key": "u2", "track_ids": ["t1"], "measures": [m6b]}],
            {("u1", 5): ("m5.png", {}, {"octave_shift": {"staff": 1, "shift_type": "down"}}), ("u2", 6): ("m6.png", {}, {})},
        )
        self.assertEqual(len(closed2), 1)
        self.assertEqual(closed2[0]["reason"], "unclosed_octave_shift_before_new_octave_start")


if __name__ == "__main__":
    unittest.main()
