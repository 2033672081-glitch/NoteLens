import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from app.score_cropper import (
    _compute_ink_mask,
    _detect_system_measure_grid,
    _estimate_local_paper_bg,
    _rectify_page_systems_for_step3,
    _resnap_staff_y_on_rectified,
    _resolve_step3_page_image_path,
)


def _make_synthetic_system_image(
    w: int = 1800,
    h: int = 640,
    x0: int = 120,
    x1: int = 1680,
    sp: float = 12.0,
    y0_top: int = 160,
    y0_bot: int = 310,
    bar_xs: list[int] | None = None,
) -> tuple[np.ndarray, list[dict]]:
    if bar_xs is None:
        bar_xs = [120, 430, 740, 1050, 1360, 1680]
    im = np.full((h, w, 3), 248, dtype=np.uint8)
    for y_base in (y0_top, y0_bot):
        for k in range(5):
            yk = int(round(y_base + k * sp))
            cv2.line(im, (x0, yk), (x1, yk), (25, 25, 25), thickness=2)
    y1_top = int(round(y0_top + 4 * sp))
    y1_bot = int(round(y0_bot + 4 * sp))
    for bx in bar_xs:
        cv2.line(im, (bx, y0_top), (bx, y1_top), (20, 20, 20), thickness=2)
        cv2.line(im, (bx, y0_bot), (bx, y1_bot), (20, 20, 20), thickness=2)
    # Add light musical noteheads so the staff is realistic
    for m_idx in range(len(bar_xs) - 1):
        mx0, mx1 = bar_xs[m_idx], bar_xs[m_idx + 1]
        for frac in (0.25, 0.5, 0.75):
            nx = int(round(mx0 + frac * (mx1 - mx0)))
            ny = int(round(y0_top + 2 * sp))
            cv2.circle(im, (nx, ny), 5, (20, 20, 20), -1)
            cv2.line(im, (nx + 5, ny), (nx + 5, ny - 26), (20, 20, 20), 2)
    staves = [
        {
            "staff_id": 1,
            "system_idx": 1,
            "staff_type": "5-line",
            "staff_lines": 5,
            "x0": float(x0),
            "x1": float(x1),
            "y0": float(y0_top),
            "y1": float(y1_top),
            "sp": float(sp),
        },
        {
            "staff_id": 2,
            "system_idx": 1,
            "staff_type": "5-line",
            "staff_lines": 5,
            "x0": float(x0),
            "x1": float(x1),
            "y0": float(y0_bot),
            "y1": float(y1_bot),
            "sp": float(sp),
        },
    ]
    return im, staves


class TestStep3GeometryRectification(unittest.TestCase):
    def test_straight_system_skipped_untouched(self) -> None:
        im, staves = _make_synthetic_system_image()
        gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
        by_sys = {1: staves}
        im_out, gray_out, by_sys_out, summary, any_rect = _rectify_page_systems_for_step3(
            im, gray, by_sys, [1], 120.0, 1680.0, 12.0
        )
        self.assertFalse(any_rect)
        self.assertFalse(summary[1]["applied"])
        self.assertIs(im_out, im)
        self.assertIs(gray_out, gray)
        self.assertIs(by_sys_out, by_sys)

    def test_tilted_multi_staff_system_rectified_and_barlines_detected(self) -> None:
        bar_xs = [120, 430, 740, 1050, 1360, 1680]
        im_clean, staves = _make_synthetic_system_image(bar_xs=bar_xs)
        h, w = im_clean.shape[:2]
        # Tilt clockwise by +1.15 degrees (staff slopes downward left-to-right)
        angle_deg = 1.15
        center = (900.0, 260.0)
        # In OpenCV, negative angle rotates clockwise (y increases with x)
        M = cv2.getRotationMatrix2D(center, -angle_deg, 1.0)
        im_tilt = cv2.warpAffine(
            im_clean, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
        )
        gray_tilt = cv2.cvtColor(im_tilt, cv2.COLOR_RGB2GRAY)

        im_rect, gray_rect, by_sys_out, summary, any_rect = _rectify_page_systems_for_step3(
            im_tilt, gray_tilt, {1: staves}, [1], 120.0, 1680.0, 12.0
        )
        self.assertTrue(any_rect)
        self.assertTrue(summary[1]["applied"])
        self.assertAlmostEqual(summary[1]["skew_deg"], angle_deg, delta=0.25)
        self.assertGreater(summary[1]["sharpness_gain"], 1.05)

        bg_r = cv2.cvtColor(_estimate_local_paper_bg(im_rect, 12.0), cv2.COLOR_RGB2GRAY)
        ink_r = _compute_ink_mask(gray_rect, bg_r)
        grid = _detect_system_measure_grid(
            ink_r, by_sys_out[1], 120.0, 1680.0, 12.0, expected_measures=5
        )
        self.assertEqual(grid["detected_count"], 5)

    def test_bowed_curved_system_detected_and_flattened(self) -> None:
        im_clean, staves = _make_synthetic_system_image()
        h, w = im_clean.shape[:2]
        x_mid = 900.0
        half_span = 780.0
        bow_amp = 6.5  # arch upward in the middle by 6.5px relative to edges
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        u = xx - np.float32(x_mid)
        # Destination y_dst corresponds to source y_src = y_dst + shift;
        # shifting y_src down in center makes staff appear bowed upward in destination.
        shift_y = np.float32(bow_amp) * (1.0 - (u / np.float32(half_span)) ** 2)
        im_bow = cv2.remap(
            im_clean, xx, yy + shift_y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
        )
        gray_bow = cv2.cvtColor(im_bow, cv2.COLOR_RGB2GRAY)

        im_rect, _gray_rect, _by_sys_out, summary, any_rect = _rectify_page_systems_for_step3(
            im_bow, gray_bow, {1: staves}, [1], 120.0, 1680.0, 12.0
        )
        self.assertTrue(any_rect)
        self.assertTrue(summary[1]["applied"])
        self.assertGreaterEqual(abs(summary[1]["bow_px"]), 4.0)
        self.assertGreater(summary[1]["sharpness_gain"], 1.05)
        self.assertEqual(im_rect.shape, im_bow.shape)

    def test_resnap_staff_y_prevents_one_space_phase_slip_onto_beam(self) -> None:
        h, w = 300, 1500
        sp = 7.0
        true_y0 = 120.0
        gray = np.full((h, w), 250, dtype=np.uint8)
        for k in range(5):
            yk = int(round(true_y0 + k * sp))
            cv2.line(gray, (100, yk), (1400, yk), 30, thickness=1)
        # Place a heavy horizontal beam exactly 1*sp above the top staff line
        beam_y = int(round(true_y0 - sp))
        cv2.line(gray, (120, beam_y), (1380, beam_y), 10, thickness=3)

        # Give Step 2 a slight +1.8px drift (within < 0.45 * sp)
        st = {
            "staff_id": 1,
            "staff_type": "5-line",
            "staff_lines": 5,
            "y0": true_y0 + 1.8,
            "y1": true_y0 + 4.0 * sp + 1.8,
            "sp": sp,
        }
        snapped = _resnap_staff_y_on_rectified(gray, st, 100.0, 1400.0)
        self.assertAlmostEqual(snapped["y0"], true_y0, delta=0.6)
        self.assertGreater(snapped["y0"], beam_y + 4.0)

    def test_resolve_step3_page_image_path_prefers_rectified(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            raw_dir = out_dir / "pages_raw"
            rect_dir = out_dir / "step3_crops" / "pages_rectified"
            raw_dir.mkdir(parents=True)
            rect_dir.mkdir(parents=True)
            raw_p = raw_dir / "page_003.png"
            rect_p = rect_dir / "page_003.png"
            raw_p.write_bytes(b"raw")

            # Missing rectified file falls back to raw
            p1 = _resolve_step3_page_image_path(
                out_dir, {"raw_file": "page_003.png", "rectified_file": "page_003.png"}, 3
            )
            self.assertEqual(p1, raw_p)

            # Existing rectified file is preferred
            rect_p.write_bytes(b"rect")
            p2 = _resolve_step3_page_image_path(
                out_dir, {"raw_file": "page_003.png", "rectified_file": "page_003.png"}, 3
            )
            self.assertEqual(p2, rect_p)


if __name__ == "__main__":
    unittest.main()
