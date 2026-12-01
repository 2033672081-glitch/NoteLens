"""Unit tests for Step 2 Band Score Extension (TAB, Drum Set, vertical OCR & mixed scores)."""
from __future__ import annotations

import unittest

from app.score_roster import (
    StaffAnchor,
    _build_pass_a_prompt,
    _build_pass_b_prompt,
    classify_percussion_pitch_mode,
    format_staff_zh_label,
    refine_tracks_common_refinement,
)
from app.step2_local_roster import _match_band_instrument_label


class TestStep2BandExtension(unittest.TestCase):
    def test_classify_percussion_decouples_tab_and_drum_kit(self) -> None:
        # 4-line / 6-line TAB must NEVER be treated as unpitched percussion
        self.assertEqual(classify_percussion_pitch_mode("Electric Bass", "Bass", staff_type="tab", clef="TAB"), (False, False))
        self.assertEqual(classify_percussion_pitch_mode("Electric Guitar", "Guitar", staff_type="tab", clef="TAB"), (False, False))
        # Drum Set (even with Japanese band score F4 bass clef) is unpitched percussion
        self.assertEqual(classify_percussion_pitch_mode("Drum Set", "Drums", staff_type="drum-kit", clef="F4"), (True, True))
        self.assertEqual(classify_percussion_pitch_mode("Drums", "Drums", staff_type="5-line", clef="F4"), (True, True))

    def test_band_label_matcher_preserves_orchestral_instruments(self) -> None:
        self.assertEqual(_match_band_instrument_label("Guitar")["canonical"], "Electric Guitar")
        self.assertEqual(_match_band_instrument_label("Gultar")["canonical"], "Electric Guitar")
        self.assertEqual(_match_band_instrument_label("Bass")["canonical"], "Electric Bass")
        self.assertEqual(_match_band_instrument_label("Drums")["staff_type"], "drum-kit")
        self.assertEqual(_match_band_instrument_label("Drums")["tk"], "unpitched")
        self.assertEqual(_match_band_instrument_label("Vocal")["canonical"], "Vocal")
        self.assertEqual(_match_band_instrument_label("Other")["canonical"], "Other")
        # Big Band jazz & Keyboard abbreviations
        self.assertEqual(_match_band_instrument_label("S.Sx./FL.")["canonical"], "Soprano Sax")
        self.assertEqual(_match_band_instrument_label("A.Sx.")["canonical"], "Alto Sax")
        self.assertEqual(_match_band_instrument_label("T.Sx.1")["players"], ["Tenor Sax 1"])
        self.assertEqual(_match_band_instrument_label("8.Sx.")["canonical"], "Baritone Sax")
        self.assertEqual(_match_band_instrument_label("8bTPT. 4")["players"], ["Trumpet 4"])
        self.assertEqual(_match_band_instrument_label("TSN.3")["players"], ["Trombone 3"])
        self.assertEqual(_match_band_instrument_label("O.S.")["staff_type"], "drum-kit")
        self.assertEqual(_match_band_instrument_label("GuitarⅡ")["players"], ["Electric Guitar 2"])
        self.assertEqual(_match_band_instrument_label("Gt.-ll")["players"], ["Electric Guitar 2"])
        self.assertTrue(_match_band_instrument_label("Keyboard")["is_grand_cap"])
        # Orchestral compound names stay untouched (return None so classical matcher handles them)
        self.assertIsNone(_match_band_instrument_label("Double Bass"))
        self.assertIsNone(_match_band_instrument_label("Contrabass"))
        self.assertIsNone(_match_band_instrument_label("Bassoon"))
        self.assertIsNone(_match_band_instrument_label("Bass Clarinet"))
        self.assertIsNone(_match_band_instrument_label("Bass Drum"))

    def test_refine_tracks_pairs_5line_plus_tab_and_mixed_symphonic(self) -> None:
        pages = [
            {
                "page_no": 1,
                "resolved_staves": [
                    {
                        "staff_id": 1, "system_idx": 1, "status": "ok",
                        "raw_label": "Violins I", "canonical_instrument": "Violins I",
                        "players": ["Violins I"], "staff_type": "5-line", "staff_lines": 5,
                        "clef": "G2", "transposition_key": "C", "grand_staff_group": None,
                    },
                    {
                        "staff_id": 2, "system_idx": 1, "status": "ok",
                        "raw_label": "Guitar", "canonical_instrument": "Electric Guitar",
                        "players": ["Electric Guitar"], "staff_type": "5-line", "staff_lines": 5,
                        "clef": "G2", "transposition_key": "C", "grand_staff_group": "TAB_1_1_2",
                    },
                    {
                        "staff_id": 3, "system_idx": 1, "status": "ok",
                        "raw_label": "Guitar", "canonical_instrument": "Electric Guitar",
                        "players": ["Electric Guitar"], "staff_type": "tab", "staff_lines": 6,
                        "clef": "TAB", "transposition_key": "C", "grand_staff_group": "TAB_1_1_2",
                    },
                    {
                        "staff_id": 4, "system_idx": 1, "status": "ok",
                        "raw_label": "Drums", "canonical_instrument": "Drum Set",
                        "players": ["Drum Set"], "staff_type": "drum-kit", "staff_lines": 5,
                        "clef": "perc", "transposition_key": "unpitched", "grand_staff_group": None,
                    },
                ],
            }
        ]
        tracks, _ = refine_tracks_common_refinement(pages, score_mode="transposing")
        by_name = {t["name"]: t for t in tracks}
        self.assertIn("Electric Guitar", by_name)
        self.assertEqual(by_name["Electric Guitar"]["staff_type"], "5-line+tab")
        self.assertEqual(by_name["Electric Guitar"]["max_staves"], 2)
        self.assertEqual(by_name["Electric Guitar"]["tab_lines"], 6)
        self.assertEqual(by_name["Drum Set"]["staff_type"], "drum-kit")
        self.assertEqual(by_name["Drum Set"]["pitch_mode"], "unpitched")
        self.assertEqual(by_name["Violins I"]["family"], "strings")

    def test_format_staff_zh_label_for_tab_pair(self) -> None:
        s_upper = {
            "staff_id": 3, "system_idx": 1, "canonical_instrument": "Electric Guitar",
            "players": ["Electric Guitar"], "staff_type": "5-line", "staff_lines": 5,
            "clef": "G2", "grand_staff_group": "TAB_3_1_3",
        }
        s_tab = {
            "staff_id": 4, "system_idx": 1, "canonical_instrument": "Electric Guitar",
            "players": ["Electric Guitar"], "staff_type": "tab", "staff_lines": 6,
            "clef": "TAB", "grand_staff_group": "TAB_3_1_3",
        }
        same_sys = [s_upper, s_tab]
        lbl_up = format_staff_zh_label(s_upper, same_sys)
        lbl_tab = format_staff_zh_label(s_tab, same_sys)
        self.assertIn("五线", lbl_up)
        self.assertNotIn("右手", lbl_up)
        self.assertIn("TAB·6", lbl_tab)
        self.assertNotIn("左手", lbl_tab)

    def test_band_prompts_strictly_opt_in(self) -> None:
        anc = [StaffAnchor(staff_id=1, system_idx=1, y0=100, y1=140, x0=100, x1=1000, sp=10.0)]
        pa_off = _build_pass_a_prompt(1, 1, enable_band_extension=False)
        pa_on = _build_pass_a_prompt(1, 1, enable_band_extension=True)
        pb_off = _build_pass_b_prompt(1, anc, {}, None, enable_band_extension=False)
        pb_on = _build_pass_b_prompt(1, anc, {}, None, enable_band_extension=True)
        self.assertNotIn("Band 扩展已开启", pa_off)
        self.assertIn("Band 扩展已开启", pa_on)
        self.assertIn("Electric Piano", pa_on)
        self.assertNotIn("Band 扩展已开启", pb_off)
        self.assertIn("Band 扩展已开启", pb_on)
        self.assertIn("Electric Piano", pb_on)


if __name__ == "__main__":
    unittest.main()
