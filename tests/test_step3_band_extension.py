"""Unit tests for Step 3 Band Extension (tab-pair cropping, Keyboard grand-2 & inter-system chord rules)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from app.score_cropper import (
    _crop_unit_dual_images,
    _group_system_staves_into_units,
)


class TestStep3BandExtension(unittest.TestCase):
    def test_group_units_pairs_5line_plus_tab_only_when_band_enabled(self) -> None:
        staves = [
            {
                "staff_id": 1, "system_idx": 1, "y0": 100.0, "y1": 140.0, "x0": 80.0, "x1": 900.0, "sp": 10.0,
                "canonical_instrument": "Vocal", "players": ["Vocal"], "track_ids": ["P01"],
                "staff_type": "5-line", "staff_lines": 5, "clef": "G2", "grand_staff_group": None,
            },
            {
                "staff_id": 2, "system_idx": 1, "y0": 220.0, "y1": 260.0, "x0": 80.0, "x1": 900.0, "sp": 10.0,
                "canonical_instrument": "Synthesizer", "players": ["Synthesizer"], "track_ids": ["P02"],
                "staff_type": "5-line", "staff_lines": 5, "clef": "G2", "grand_staff_group": "G1_1_2",
            },
            {
                "staff_id": 3, "system_idx": 1, "y0": 320.0, "y1": 360.0, "x0": 80.0, "x1": 900.0, "sp": 10.0,
                "canonical_instrument": "Synthesizer", "players": ["Synthesizer"], "track_ids": ["P02"],
                "staff_type": "5-line", "staff_lines": 5, "clef": "F4", "grand_staff_group": "G1_1_2",
            },
            {
                "staff_id": 4, "system_idx": 1, "y0": 440.0, "y1": 480.0, "x0": 80.0, "x1": 900.0, "sp": 10.0,
                "canonical_instrument": "Electric Guitar", "players": ["Electric Guitar"], "track_ids": ["P03"],
                "staff_type": "5-line", "staff_lines": 5, "clef": "G2", "grand_staff_group": "TAB_1_1_4",
            },
            {
                "staff_id": 5, "system_idx": 1, "y0": 520.0, "y1": 580.0, "x0": 80.0, "x1": 900.0, "sp": 12.0,
                "canonical_instrument": "Electric Guitar", "players": ["Electric Guitar"], "track_ids": ["P03"],
                "staff_type": "tab", "staff_lines": 6, "clef": "TAB", "grand_staff_group": "TAB_1_1_4",
            },
            {
                "staff_id": 6, "system_idx": 1, "y0": 660.0, "y1": 700.0, "x0": 80.0, "x1": 900.0, "sp": 10.0,
                "canonical_instrument": "Drum Set", "players": ["Drum Set"], "track_ids": ["P04"],
                "staff_type": "drum-kit", "staff_lines": 5, "clef": "perc", "grand_staff_group": None,
            },
        ]
        # With Band extension enabled: 4 units (Vocal, Synthesizer grand-2, Guitar tab-pair, Drum Set)
        u_band = _group_system_staves_into_units(staves, {"P02"}, {"synthesizer"}, set(), enable_band_extension=True)
        self.assertEqual(len(u_band), 4)
        self.assertEqual(u_band[1]["unit_kind"], "grand-2")
        self.assertEqual(u_band[2]["unit_kind"], "tab-pair")
        self.assertTrue(u_band[2]["is_tab_pair"])
        self.assertEqual(u_band[2]["tab_lines"], 6)
        self.assertEqual(u_band[2]["staff_type"], "5-line+tab")
        self.assertEqual(u_band[3]["staff_type"], "drum-kit")
        self.assertTrue(u_band[3]["is_unpitched"])

        # With Band extension disabled: Guitar 5-line & TAB stay separate single units
        u_off = _group_system_staves_into_units(staves, {"P02"}, {"synthesizer"}, set(), enable_band_extension=False)
        self.assertEqual(len(u_off), 5)
        self.assertFalse(any(u.get("is_tab_pair") for u in u_off))

    def test_inter_system_chord_symbol_kept_on_resting_vocal_not_stolen_by_drums(self) -> None:
        # Synthetic page: System 1 Drums at y=80..120 (actively playing notes),
        # System 2 Vocal at y=240..280 (all rest!), with a chord symbol 'Cm7' at y=185..205 (mid-corridor!)
        h, w = 360, 640
        rgb = np.full((h, w, 3), 255, dtype=np.uint8)
        # Draw Drums 5 lines (y=80,90,100,110,120) + dense note blobs in bar 1
        for y in range(80, 121, 10):
            rgb[y : y + 2, 60:580] = 0
        for nx in range(120, 520, 40):
            rgb[86:116, nx : nx + 8] = 0
        # Draw Vocal 5 lines (y=240..280) with whole-rest only
        for y in range(240, 281, 10):
            rgb[y : y + 2, 60:580] = 0
        rgb[251:256, 310:324] = 0
        # Draw a chord symbol blob 'Cm7' floating at y=185..203 (frac ~ 0.62, well below Drums y=120)
        rgb[185:203, 180:225] = 0

        gray = rgb[:, :, 0].copy()
        bg_rgb = np.full_like(rgb, 255)
        ink = (gray < 180).astype(np.uint8)

        u_drums = {
            "unit_idx": 1, "system_idx": 1, "unit_kind": "single", "is_grand": False,
            "staff_ids": [1], "y0": 80.0, "y1": 120.0, "x0": 60.0, "x1": 580.0, "sp": 10.0,
            "label_zh": "架子鼓", "canonical_instrument": "Drum Set", "players": ["Drum Set"],
            "track_ids": ["P06"], "all_rest": False, "staff_type": "drum-kit", "is_unpitched": True,
        }
        u_vocal = {
            "unit_idx": 2, "system_idx": 2, "unit_kind": "single", "is_grand": False,
            "staff_ids": [2], "y0": 240.0, "y1": 280.0, "x0": 60.0, "x1": 580.0, "sp": 10.0,
            "label_zh": "主唱/人声", "canonical_instrument": "Vocal", "players": ["Vocal"],
            "track_ids": ["P01"], "all_rest": True, "staff_type": "5-line", "is_unpitched": False,
        }
        grid = {"x_left": 60.0, "x_right": 580.0, "barline_xs": [60.0, 580.0], "measure_boxes": [[60.0, 580.0]]}

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            res_voc = _crop_unit_dual_images(
                rgb, gray, bg_rgb, ink, u_vocal, u_drums, None, 120.0, None, grid, 1,
                clean_dst=root / "voc_clean.png", ghost_dst=root / "voc_ghost.png",
                windows_dir=root / "win", roi_dir=root / "roi", masks_dir=root / "masks", doubts_dir=root / "doubts",
                page_no=1, unit_idx=2, prev_is_same_sys=False, next_is_same_sys=False,
                enable_band_extension=True,
            )
            res_drm = _crop_unit_dual_images(
                rgb, gray, bg_rgb, ink, u_drums, None, u_vocal, None, 240.0, grid, 1,
                clean_dst=root / "drm_clean.png", ghost_dst=root / "drm_ghost.png",
                windows_dir=root / "win", roi_dir=root / "roi", masks_dir=root / "masks", doubts_dir=root / "doubts",
                page_no=1, unit_idx=1, prev_is_same_sys=False, next_is_same_sys=False,
                enable_band_extension=True,
            )
            # Zero false doubts on BOTH Vocal and Drums
            self.assertEqual(res_voc["doubts"], [])
            self.assertEqual(res_drm["doubts"], [])
            # Verify the chord symbol pixels (y=185..203, x=180..225) are OWNED by Vocal (owner==1)
            # and EXCLUDED from Drums (owner==2)!
            from PIL import Image
            voc_om = np.asarray(Image.open(root / "masks" / res_voc["mask_file"]).convert("L"))
            vx0, vy0 = res_voc["roi_bbox_px"][0], res_voc["roi_bbox_px"][1]
            chord_on_voc = voc_om[185 - vy0 : 203 - vy0, 180 - vx0 : 225 - vx0]
            self.assertTrue((chord_on_voc == 1).all())

            drm_om = np.asarray(Image.open(root / "masks" / res_drm["mask_file"]).convert("L"))
            dx0, dy0 = res_drm["roi_bbox_px"][0], res_drm["roi_bbox_px"][1]
            chord_on_drm = drm_om[185 - dy0 : 203 - dy0, 180 - dx0 : 225 - dx0]
            self.assertTrue((chord_on_drm == 2).all())

    def test_inter_system_barline_tick_grazing_coda_and_chord_stays_on_lower_system(self) -> None:
        # Synthetic page: System 1 1-line Percussion at y=80 with a 2px vertical barline tick y=70..94,
        # grazing a System 2 Coda + Chord cluster at y=95..140 above System 2 Vocal at y=165..205!
        h, w = 260, 640
        rgb = np.full((h, w, 3), 255, dtype=np.uint8)
        # 1-line Percussion at y=80..81 + vertical barline tick at x=300..301, y=70..94
        rgb[80:82, 60:580] = 0
        rgb[70:95, 300:302] = 0
        # System 2 top-of-system 'to Coda (2) E' touching tip of barline tick at y=95
        rgb[95:115, 290:312] = 0   # '(2)' circle grazing x=300..301
        rgb[114:136, 296:322] = 0  # 'E' of chord directly under '(2)'
        # System 2 Vocal staff at y=165..205 (sp=10)
        for y in range(165, 206, 10):
            rgb[y : y + 2, 60:580] = 0

        gray = rgb[:, :, 0].copy()
        bg_rgb = np.full_like(rgb, 255)
        ink = (gray < 180).astype(np.uint8)

        u_perc = {
            "unit_idx": 1, "system_idx": 1, "unit_kind": "single", "is_grand": False,
            "staff_ids": [1], "y0": 80.0, "y1": 81.0, "x0": 60.0, "x1": 580.0, "sp": 10.0,
            "label_zh": "打击乐", "canonical_instrument": "Percussion", "players": ["Percussion"],
            "track_ids": ["P07"], "all_rest": False, "staff_type": "1-line", "is_unpitched": True,
        }
        u_vocal = {
            "unit_idx": 2, "system_idx": 2, "unit_kind": "single", "is_grand": False,
            "staff_ids": [2], "y0": 165.0, "y1": 205.0, "x0": 60.0, "x1": 580.0, "sp": 10.0,
            "label_zh": "主唱/人声", "canonical_instrument": "Vocal", "players": ["Vocal"],
            "track_ids": ["P01"], "all_rest": False, "staff_type": "5-line", "is_unpitched": False,
        }
        grid = {"x_left": 60.0, "x_right": 580.0, "barline_xs": [60.0, 580.0], "measure_boxes": [[60.0, 580.0]]}

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            res_voc = _crop_unit_dual_images(
                rgb, gray, bg_rgb, ink, u_vocal, u_perc, None, 81.0, None, grid, 1,
                clean_dst=root / "voc_clean.png", ghost_dst=root / "voc_ghost.png",
                windows_dir=root / "win", roi_dir=root / "roi", masks_dir=root / "masks", doubts_dir=root / "doubts",
                page_no=1, unit_idx=2, prev_is_same_sys=False, next_is_same_sys=False,
                enable_band_extension=True,
            )
            res_perc = _crop_unit_dual_images(
                rgb, gray, bg_rgb, ink, u_perc, None, u_vocal, None, 165.0, grid, 1,
                clean_dst=root / "perc_clean.png", ghost_dst=root / "perc_ghost.png",
                windows_dir=root / "win", roi_dir=root / "roi", masks_dir=root / "masks", doubts_dir=root / "doubts",
                page_no=1, unit_idx=1, prev_is_same_sys=False, next_is_same_sys=False,
                enable_band_extension=True,
            )
            from PIL import Image
            voc_om = np.asarray(Image.open(root / "masks" / res_voc["mask_file"]).convert("L"))
            vx0, vy0 = res_voc["roi_bbox_px"][0], res_voc["roi_bbox_px"][1]
            # The chord 'E' (y=115..135) MUST be owned by Vocal (1), NOT stolen by Percussion!
            self.assertTrue((voc_om[115 - vy0 : 135 - vy0, 297 - vx0 : 321 - vx0] == 1).all())

            perc_om = np.asarray(Image.open(root / "masks" / res_perc["mask_file"]).convert("L"))
            px0, py0 = res_perc["roi_bbox_px"][0], res_perc["roi_bbox_px"][1]
            self.assertTrue((perc_om[115 - py0 : 135 - py0, 297 - px0 : 321 - px0] == 2).all())


if __name__ == "__main__":
    unittest.main()
