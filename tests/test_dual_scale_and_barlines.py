"""Regression tests for dual-scale chamber staff detection, short demo mini-staff rejection,
keyboard family / 1-line non-percussion guard, Step 2 Round 2 staff_id mapping, and Step 3
dual-scale barline detection & suspect recall."""
from __future__ import annotations

import argparse
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from app import agent_step4_cli
from app.score_cropper import (
    _assess_system_barline_suspect,
    _detect_system_measure_grid,
)
from app.score_roster import (
    classify_percussion_pitch_mode,
    detect_page_staves_and_systems,
    refine_tracks_common_refinement,
)


def _draw_5line_staff(
    img: np.ndarray,
    x0: int,
    x1: int,
    y0: int,
    sp: int,
    thickness: int = 2,
    barlines: list[int] | None = None,
) -> None:
    for k in range(5):
        y = y0 + k * sp
        img[y : y + thickness, x0:x1] = 0
    y1 = y0 + 4 * sp + thickness
    if barlines:
        for bx in barlines:
            img[y0:y1, bx : bx + 2] = 0


class TestDualScaleAndBarlines(unittest.TestCase):
    def test_dual_scale_fullwidth_accompaniment_detected_and_short_demo_rejected(self) -> None:
        """Full-width small Violin/Cello cue staves above Piano MUST be detected,
        while short inline editorial/ossia/footnote mini-staves MUST be rejected."""
        h, w = 2200, 1700
        img = np.full((h, w), 255, dtype=np.uint8)
        x0, x1 = 150, 1550
        bars = [150, 480, 820, 1180, 1548]

        # System 1: 2 full-width small staves (sp=7) + 2 full-width Piano staves (sp=12)
        s1_ys = [(240, 7), (320, 7), (430, 12), (550, 12)]
        for y0, sp in s1_ys:
            _draw_5line_staff(img, x0, x1, y0, sp, thickness=2, barlines=bars)
        # Left system barline & Piano grand-staff internal barlines
        img[240 : 550 + 48 + 2, x0 : x0 + 3] = 0
        for bx in bars:
            img[430 : 550 + 48 + 2, bx : bx + 2] = 0

        # Short inline demo mini-staff #1 (centered editorial example, 440px wide, sp=7)
        _draw_5line_staff(img, 600, 1040, 740, 7, thickness=2, barlines=[600, 820, 1038])

        # Short inline ossia mini-staff #2 (left-aligned snippet, 520px wide, sp=7)
        _draw_5line_staff(img, 150, 670, 920, 7, thickness=2, barlines=[150, 410, 668])

        # System 2: legitimately shorter final coda system (all 4 staves end at x=1050, aligned together!)
        coda_x1 = 1050
        coda_bars = [150, 450, 750, 1048]
        s2_ys = [(1150, 7), (1230, 7), (1340, 12), (1460, 12)]
        for y0, sp in s2_ys:
            _draw_5line_staff(img, x0, coda_x1, y0, sp, thickness=2, barlines=coda_bars)
        img[1150 : 1460 + 48 + 2, x0 : x0 + 3] = 0
        for bx in coda_bars:
            img[1340 : 1460 + 48 + 2, bx : bx + 2] = 0

        # Short footnote example mini-staff #3 at bottom (480px wide, sp=7)
        _draw_5line_staff(img, 500, 980, 1820, 7, thickness=2, barlines=[500, 740, 978])

        with tempfile.TemporaryDirectory() as td:
            png_path = Path(td) / "dual_vs_demo.png"
            Image.fromarray(img).save(png_path)
            staves, meta = detect_page_staves_and_systems(str(png_path))

        # Must detect all 8 real staves (4 in S1 + 4 in coda S2) and ZERO of the 3 short mini-staves
        self.assertEqual(len(staves), 8, f"Expected 8 staves, got {len(staves)}: {[(round(s.y0), round(s.x0), round(s.x1), round(s.sp,1)) for s in staves]}")
        self.assertTrue(all(s.staff_type == "5-line" for s in staves))
        # Verify none of the 3 short demo bands (y~740, y~920, y~1820) slipped in
        for demo_y in (740, 920, 1820):
            self.assertFalse(
                any(abs(s.y0 - demo_y) < 35 for s in staves),
                f"Short demo mini-staff near y={demo_y} should have been rejected!",
            )
        # Verify 2 systems of [4, 4]
        by_sys: dict[int, int] = {}
        for s in staves:
            by_sys[s.system_idx] = by_sys.get(s.system_idx, 0) + 1
        self.assertEqual(list(by_sys.values()), [4, 4])
        self.assertGreaterEqual(float(meta.get("med_sp") or 0.0), 10.0)

    def test_piano_keyboard_family_and_1line_non_percussion_guard(self) -> None:
        """A stray 1-line anchor must never turn Piano/Violin/Cello into unpitched percussion,
        and Piano tracks must receive family='keyboard' rather than 'winds_brass_harp'."""
        for inst in ("Piano", "Violin", "Cello", "Flute", "Voice"):
            self.assertEqual(
                classify_percussion_pitch_mode(inst, inst, staff_type="1-line", clef="G2"),
                (False, False),
                f"{inst} must never become percussion from stray 1-line staff_type",
            )
        # Explicit PERC clef or real percussion instrument still classifies as percussion
        self.assertEqual(
            classify_percussion_pitch_mode("Snare Drum", "Snare", staff_type="1-line", clef="PERC"),
            (True, True),
        )

        pages = [
            {
                "page_no": 1,
                "resolved_staves": [
                    {
                        "staff_id": 1, "system_idx": 1, "status": "ok",
                        "raw_label": "Violin", "canonical_instrument": "Violin",
                        "players": ["Violin"], "staff_type": "5-line", "staff_lines": 5,
                        "clef": "G2", "transposition_key": "C", "grand_staff_group": None,
                    },
                    {
                        "staff_id": 2, "system_idx": 1, "status": "ok",
                        "raw_label": "Cello", "canonical_instrument": "Cello",
                        "players": ["Cello"], "staff_type": "5-line", "staff_lines": 5,
                        "clef": "F4", "transposition_key": "C", "grand_staff_group": None,
                    },
                    {
                        "staff_id": 3, "system_idx": 1, "status": "ok",
                        "raw_label": "Piano", "canonical_instrument": "Piano",
                        "players": ["Piano"], "staff_type": "5-line", "staff_lines": 5,
                        "clef": "G2", "transposition_key": "C", "grand_staff_group": "GS_1_1_3",
                    },
                    {
                        "staff_id": 4, "system_idx": 1, "status": "ok",
                        "raw_label": "Piano", "canonical_instrument": "Piano",
                        "players": ["Piano"], "staff_type": "5-line", "staff_lines": 5,
                        "clef": "F4", "transposition_key": "C", "grand_staff_group": "GS_1_1_3",
                    },
                ],
            }
        ]
        tracks, _ = refine_tracks_common_refinement(pages, score_mode="concert")
        by_name = {t["name"]: t for t in tracks}
        self.assertEqual(by_name["Piano"]["family"], "keyboard")
        self.assertEqual(by_name["Piano"]["pitch_mode"], "pitched")
        str_tracks = [t for t in tracks if t["name"] != "Piano"]
        self.assertEqual(len(str_tracks), 2)
        self.assertTrue(all(t["family"] == "strings" for t in str_tracks))

    def test_step2_apply_round2_preserves_renumbered_geometry(self) -> None:
        """After Round 1 deletes a spurious staff and renumbers resolved_staves 1..4,
        Round 2 edits referencing staff_id 1..4 without y0/y1 must NOT clobber geometry
        from pre-deletion local_anchors!"""
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td)
            (run_dir / "pages_raw").mkdir(parents=True, exist_ok=True)
            (run_dir / "pages_numbered").mkdir(parents=True, exist_ok=True)
            raw_img = np.full((800, 600, 3), 255, dtype=np.uint8)
            Image.fromarray(raw_img).save(run_dir / "pages_raw" / "page_001.png")

            # Original CV local_anchors had a spurious staff #2 at y=160..162 between Violin and Cello
            local_anchors = [
                {"staff_id": 1, "system_idx": 1, "y0": 100.0, "y1": 128.0, "x0": 60.0, "x1": 540.0, "sp": 7.0, "staff_type": "5-line", "staff_lines": 5},
                {"staff_id": 2, "system_idx": 1, "y0": 160.0, "y1": 162.0, "x0": 60.0, "x1": 540.0, "sp": 7.0, "staff_type": "1-line", "staff_lines": 1},
                {"staff_id": 3, "system_idx": 1, "y0": 200.0, "y1": 228.0, "x0": 60.0, "x1": 540.0, "sp": 7.0, "staff_type": "5-line", "staff_lines": 5},
                {"staff_id": 4, "system_idx": 1, "y0": 300.0, "y1": 348.0, "x0": 60.0, "x1": 540.0, "sp": 12.0, "staff_type": "5-line", "staff_lines": 5},
                {"staff_id": 5, "system_idx": 1, "y0": 420.0, "y1": 468.0, "x0": 60.0, "x1": 540.0, "sp": 12.0, "staff_type": "5-line", "staff_lines": 5},
            ]
            # State after Round 1 already deleted anchor #2 and renumbered resolved_staves to 1..4
            resolved_r1 = [
                {**local_anchors[0], "staff_id": 1, "status": "ok", "canonical_instrument": "Violin", "players": ["Violin"], "clef": "G2", "transposition_key": "C"},
                {**local_anchors[2], "staff_id": 2, "status": "ok", "canonical_instrument": "Cello", "players": ["Cello"], "clef": "F4", "transposition_key": "C"},
                {**local_anchors[3], "staff_id": 3, "status": "ok", "canonical_instrument": "Piano", "players": ["Piano"], "clef": "G2", "transposition_key": "C", "grand_staff_group": "GS_1_1_3"},
                {**local_anchors[4], "staff_id": 4, "status": "ok", "canonical_instrument": "Piano", "players": ["Piano"], "clef": "F4", "transposition_key": "C", "grand_staff_group": "GS_1_1_3"},
            ]
            roster = {
                "score_mode": "concert",
                "metrics": {"agent_step2_apply_count": 1},
                "pages": [
                    {
                        "page_no": 1,
                        "excluded": False,
                        "is_music_page": True,
                        "page_category": "music",
                        "image_path": str(run_dir / "pages_raw" / "page_001.png"),
                        "numbered_image": str(run_dir / "pages_numbered" / "page_001.png"),
                        "local_anchors": local_anchors,
                        "resolved_staves": resolved_r1,
                    }
                ],
            }
            (run_dir / "step2_roster.json").write_text(json.dumps(roster, ensure_ascii=False), encoding="utf-8")

            # Round 2 patch updates clef on staff_id=2 (Cello) WITHOUT resending y0/y1
            patch_payload = {
                "pages": [
                    {
                        "page_no": 1,
                        "staves": [
                            {"staff_id": 1, "system_idx": 1, "canonical_instrument": "Violin", "players": ["Violin"], "clef": "G2"},
                            {"staff_id": 2, "system_idx": 1, "canonical_instrument": "Cello", "players": ["Cello"], "clef": "C4"},
                            {"staff_id": 3, "system_idx": 1, "canonical_instrument": "Piano", "players": ["Piano"], "clef": "G2", "grand_staff_group": "GS_1_1_3"},
                            {"staff_id": 4, "system_idx": 1, "canonical_instrument": "Piano", "players": ["Piano"], "clef": "F4", "grand_staff_group": "GS_1_1_3"},
                        ],
                    }
                ]
            }
            patch_file = run_dir / "patch_r2.json"
            patch_file.write_text(json.dumps(patch_payload, ensure_ascii=False), encoding="utf-8")

            res = agent_step4_cli.cmd_step2_apply(run_dir, str(patch_file))
            self.assertTrue(res.get("ok"), f"cmd_step2_apply failed: {res}")

            updated = json.loads((run_dir / "step2_roster.json").read_text(encoding="utf-8"))
            st_after = updated["pages"][0]["resolved_staves"]
            self.assertEqual(len(st_after), 4)
            # Cello (staff_id=2) MUST keep y0=200.0 (NOT clobbered to deleted 1-line anchor y0=160.0!)
            self.assertEqual([float(s["y0"]) for s in st_after], [100.0, 200.0, 300.0, 420.0])
            self.assertEqual(st_after[1]["clef"], "C4")
            self.assertEqual(st_after[1]["staff_type"], "5-line")

    def test_step3_dual_scale_barlines_survive_slur_and_tilt_and_suspect_recall(self) -> None:
        """Dual-scale system barlines crossed by a horizontal slur and slightly tilted
        must still be detected; and wide 1-bar / 2-bar / truncated systems must flag suspect."""
        h, w = 500, 1500
        ink = np.zeros((h, w), dtype=np.uint8)
        x0, x1 = 120, 1420
        staves = [
            {"y0": 60.0, "y1": 88.0, "sp": 7.0, "x0": float(x0), "x1": float(x1), "staff_type": "5-line"},
            {"y0": 140.0, "y1": 168.0, "sp": 7.0, "x0": float(x0), "x1": float(x1), "staff_type": "5-line"},
            {"y0": 240.0, "y1": 288.0, "sp": 12.0, "x0": float(x0), "x1": float(x1), "staff_type": "5-line"},
            {"y0": 350.0, "y1": 398.0, "sp": 12.0, "x0": float(x0), "x1": float(x1), "staff_type": "5-line"},
        ]
        # Draw 5-line staves
        for s in staves:
            sp = int(round(s["sp"]))
            for k in range(5):
                y = int(round(s["y0"])) + k * sp
                ink[y : y + 2, x0:x1] = 1

        # Draw left/right + 4 internal barlines (5 measures total)
        bar_xs = [120, 380, 640, 900, 1160, 1418]
        for bi, bx in enumerate(bar_xs):
            # Slight scan tilt (+2px bottom shift on barline #3)
            shift_bot = 2 if bi == 3 else 0
            for si, s in enumerate(staves):
                dx = shift_bot if si >= 2 else 0
                ink[int(s["y0"]) : int(s["y1"]) + 2, bx + dx : bx + dx + 2] = 1
            # Piano grand-staff corridor barline
            ink[288:351, bx + shift_bot : bx + shift_bot + 2] = 1

        # Draw a thick horizontal slur/tie crossing barline at x=640 across Piano RH & LH
        cv2.ellipse(ink, (640, 265), (40, 8), 0, 190, 350, 1, 3)
        cv2.ellipse(ink, (640, 375), (40, 8), 0, 10, 170, 1, 3)

        grid = _detect_system_measure_grid(
            ink,
            staves,
            float(x0),
            float(x1),
            12.0,
            grand_staff_pairs=[(288.0, 350.0)],
        )
        self.assertEqual(grid["detected_count"], 5, f"Expected 5 bars, got {grid['barline_xs']}")

        # Suspect recall checks:
        # 1) Single-measure full-width system (n==1, w=1300 >> 32*12=384) MUST flag suspect
        r1 = _assess_system_barline_suspect(1, [[120.0, 1420.0]], 12.0, "")
        self.assertTrue(len(r1) >= 1, "n==1 wide single bar must flag suspect")
        # 2) 2-bar system with 1 wide merged bar (w=800 >> 24*12=288) MUST flag suspect
        r2 = _assess_system_barline_suspect(1, [[120.0, 620.0], [620.0, 1420.0]], 12.0, "")
        self.assertTrue(len(r2) >= 1, "n==2 wide bar must flag suspect")
        # 3) Cross-system double-merged bar vs page_med_bar_w=200 MUST flag suspect
        r3 = _assess_system_barline_suspect(
            2,
            [[120.0, 520.0], [520.0, 920.0], [920.0, 1320.0]],
            12.0,
            "",
            page_med_bar_w=200.0,
            page_ref_x1=1420.0,
        )
        self.assertTrue(len(r3) >= 1, "double-merged bars vs page_med_bar_w must flag suspect")
        # 4) Truncated right edge on non-last system MUST flag suspect
        r4 = _assess_system_barline_suspect(
            1,
            [[120.0, 320.0], [320.0, 520.0], [520.0, 720.0]],
            12.0,
            "",
            page_med_bar_w=200.0,
            page_ref_x1=1420.0,
            is_last_system_on_page=False,
        )
        self.assertTrue(len(r4) >= 1, "truncated right edge on non-last system must flag suspect")


if __name__ == "__main__":
    unittest.main()
