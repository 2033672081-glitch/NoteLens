"""Unit tests for upgraded Step 3 AI Triage (barline_suspect repair, split_needed seam split, Band prompt)
and universal non-Band top-of-page reach & inter-system pinch-neck protection."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from app.score_cropper import (
    _crop_unit_dual_images,
    _sever_corridors_for_cc,
    _snap_x_to_nearest_barline,
    triage_step3_doubts_with_llm,
)


class TestStep3AiTriageAndUniversalGuards(unittest.TestCase):
    def test_non_band_dense_orchestral_top_rehearsal_box_not_shaved(self) -> None:
        # Dense orchestral score: sp=7.0, top staff y=140..168, rehearsal box [A] at y=74..122 (66px above y0 > 8*7=56px)
        h, w = 260, 640
        rgb = np.full((h, w, 3), 255, dtype=np.uint8)
        for k in range(5):
            y = 140 + k * 7
            rgb[y : y + 2, 60:580] = 0
        # Tall rehearsal box [A] at y=74..122, x=400..440
        rgb[74:78, 400:440] = 0
        rgb[118:122, 400:440] = 0
        rgb[74:122, 400:404] = 0
        rgb[74:122, 436:440] = 0

        gray = rgb[:, :, 0].copy()
        bg_rgb = np.full_like(rgb, 255)
        ink = (gray < 180).astype(np.uint8)
        u_top = {
            "unit_idx": 1, "system_idx": 1, "unit_kind": "single", "is_grand": False,
            "staff_ids": [1], "y0": 140.0, "y1": 168.0, "x0": 60.0, "x1": 580.0, "sp": 7.0,
            "label_zh": "长笛", "canonical_instrument": "Flute", "players": ["Flute"],
            "track_ids": ["P01"], "all_rest": False, "staff_type": "5-line", "is_unpitched": False,
        }
        grid = {"x_left": 60.0, "x_right": 580.0, "barline_xs": [60.0, 580.0], "measure_boxes": [[60.0, 580.0]]}
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            res = _crop_unit_dual_images(
                rgb, gray, bg_rgb, ink, u_top, None, None, None, None, grid, 1,
                clean_dst=root / "c.png", ghost_dst=root / "g.png",
                windows_dir=root / "w", roi_dir=root / "r", masks_dir=root / "m", doubts_dir=root / "d",
                page_no=1, unit_idx=1, prev_is_same_sys=False, next_is_same_sys=False,
                enable_band_extension=False,
            )
            # Top border of [A] (y=74) must be strictly inside roi_bbox_px with white breathing room above it
            self.assertLess(res["roi_bbox_px"][1], 70)
            clean_arr = np.asarray(Image.open(root / "c.png").convert("L"))
            # Top row of clean crop must be pure white (no shaving of [A]!)
            self.assertEqual(int((clean_arr[0, :] < 180).sum()), 0)

    def test_non_band_inter_system_pinch_neck_severed(self) -> None:
        h, w = 260, 640
        ink = np.zeros((h, w), dtype=np.uint8)
        ink[80:82, 60:580] = 1
        ink[70:95, 300:302] = 1   # 2px barline tick hanging down from System 1
        ink[95:132, 286:318] = 1  # System 2 top mark grazing tick at y=95
        ink[165:167, 60:580] = 1
        cc = _sever_corridors_for_cc(
            ink,
            own_a=163, own_b=205, up_b=83, dn_a=None,
            bar_xs_roi=[60, 580], sp=10.0, staff_h=40.0,
            prev_is_same_sys=False, next_is_same_sys=False,
            enable_band_extension=False,
        )
        # Pinch neck at y=93..94 must be cleanly severed even when enable_band_extension=False
        self.assertEqual(int(cc[93:95, 299:303].sum()), 0)
        self.assertGreater(int(cc[96:130, 286:318].sum()), 500)

    def test_barline_suspect_ai_repair_snaps_to_real_barline_and_clears_suspect(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            raw_dir = out_dir / "pages_raw"
            crops_root = out_dir / "step3_crops"
            for sub in ("roi", "masks", "clean", "ghost", "windows", "pages_grid", "doubts"):
                (crops_root / sub).mkdir(parents=True, exist_ok=True)
            raw_dir.mkdir(parents=True, exist_ok=True)

            # Page 1000x300 with system x=[100..900], y=[60..220], real barlines at x=100, 500, 704 (missed!), 900
            img = np.full((300, 1000, 3), 255, dtype=np.uint8)
            for y in (60, 70, 80, 90, 100, 180, 190, 200, 210, 220):
                img[y : y + 2, 100:900] = 0
            for bx in (100, 500, 704, 900):
                img[60:222, bx : bx + 3] = 0
            raw_p = raw_dir / "page_001.png"
            Image.fromarray(img).save(raw_p)

            # Verify _snap_x_to_nearest_barline snaps 700.0 -> 704..706
            gray = img[:, :, 0]
            snapped = _snap_x_to_nearest_barline(gray, 700.0, 60.0, 220.0, 10.0, 100.0, 900.0)
            self.assertTrue(702.0 <= snapped <= 707.0, f"expected snap near 704, got {snapped}")

            # Build minimal step3_page_layout.json with 0 corridor doubts, 1 barline_suspect page
            roi_p = crops_root / "roi" / "p001_u01_roi.png"
            bg_p = crops_root / "roi" / "p001_u01_bg.png"
            mk_p = crops_root / "masks" / "p001_u01_mask.png"
            amk_p = crops_root / "masks" / "p001_u01_auto.png"
            Image.fromarray(img[40:140, 80:920]).save(roi_p)
            Image.fromarray(np.full((100, 840, 3), 255, dtype=np.uint8)).save(bg_p)
            om = np.zeros((100, 840), dtype=np.uint8)
            om[20:62, 20:820] = 1
            Image.fromarray(om, mode="L").save(mk_p)
            Image.fromarray(om, mode="L").save(amk_p)

            layout = {
                "layout_run_id": "test_bl_run",
                "band_extension": True,
                "window_bars": 3,
                "window_overlap": 1,
                "total_pages": 1,
                "total_units": 1,
                "total_measures": 2,
                "ai_triage_pass": 0,
                "pages": [
                    {
                        "page_no": 1,
                        "raw_file": "page_001.png",
                        "width": 1000,
                        "height": 300,
                        "global_m_start": 1,
                        "global_m_end": 2,
                        "barline_suspect": True,
                        "barline_suspect_reasons": ["S1 存在过宽小节（疑似漏检小节线）"],
                        "barline_user_edited": False,
                        "systems": [
                            {
                                "system_idx": 1,
                                "y0": 60.0,
                                "y1": 220.0,
                                "sp": 10.0,
                                "x_left": 100.0,
                                "x_right": 900.0,
                                "barline_xs": [100.0, 500.0, 900.0],
                                "auto_barline_xs": [100.0, 500.0, 900.0],
                                "measure_boxes": [[100.0, 500.0], [500.0, 900.0]],
                                "measure_count": 2,
                                "global_m_start": 1,
                                "global_m_end": 2,
                                "barline_suspect": True,
                                "barline_suspect_reasons": ["S1 存在过宽小节（疑似漏检小节线）"],
                                "barline_user_edited": False,
                                "warning": "疑似漏线",
                            }
                        ],
                        "units": [
                            {
                                "unit_idx": 1,
                                "system_idx": 1,
                                "staff_ids": [1],
                                "y0": 60.0,
                                "y1": 100.0,
                                "sp": 10.0,
                                "label_zh": "主唱/人声",
                                "canonical_instrument": "Vocal",
                                "roi_bbox_px": [80, 40, 920, 140],
                                "own_band_roi": [20, 60],
                                "roi_file": "p001_u01_roi.png",
                                "bg_file": "p001_u01_bg.png",
                                "mask_file": "p001_u01_mask.png",
                                "auto_mask_file": "p001_u01_auto.png",
                                "clean_file": "p001_u01_clean.png",
                                "ghost_file": "p001_u01_ghost.png",
                                "global_m_start": 1,
                                "global_m_end": 2,
                                "user_edited": False,
                                "doubts": [],
                            }
                        ],
                    }
                ],
            }
            (out_dir / "step3_page_layout.json").write_text(json.dumps(layout, ensure_ascii=False, indent=2), encoding="utf-8")

            def _mock_bl_vision(_cfg, _prompt, **kwargs):
                # AI reports missed barline at ratio 0.75 (= 100 + 0.75 * 800 = 700, near real 704)
                return {
                    "text": json.dumps({
                        "systems": [{
                            "system_idx": 1,
                            "status": "fixed",
                            "remove_labels": [],
                            "add_x_ratios": [0.75],
                            "reason_zh": "0.75处漏检了一条小节线",
                        }]
                    }, ensure_ascii=False),
                    "usage": {"prompt_tokens": 150, "completion_tokens": 40, "total_tokens": 190},
                }

            with patch("app.llm_client.vision", side_effect=_mock_bl_vision):
                res = triage_step3_doubts_with_llm(out_dir, max_workers=1, force_resolve=False)

            self.assertEqual(res["api_calls"], 1)
            self.assertEqual(res["barlines_fixed_pages"], [1])
            self.assertEqual(res["barlines_uncertain_pages"], [])
            updated_layout = json.loads((out_dir / "step3_page_layout.json").read_text(encoding="utf-8"))
            p1 = updated_layout["pages"][0]
            self.assertFalse(p1["barline_suspect"])
            s1_xs = p1["systems"][0]["barline_xs"]
            self.assertEqual(len(s1_xs), 4)
            self.assertTrue(702.0 <= s1_xs[2] <= 707.0, f"expected snapped barline near 704, got {s1_xs}")
            self.assertEqual(updated_layout["total_measures"], 3)


if __name__ == "__main__":
    unittest.main()
