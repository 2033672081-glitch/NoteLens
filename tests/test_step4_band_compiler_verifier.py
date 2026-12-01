"""Unit tests for Step 4 Phase 4.1 (Universal MusicXML 4.0 compiler & Band/Jazz semantic translation)
and Phase 4.2 (4a Copista-28m routing guard & 4c deterministic TAB/Drum/Chord cross-verification).
Zero external API calls."""

from __future__ import annotations

import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest import mock

from PIL import Image, ImageDraw

from app.music_techniques import (
    normalize_band_direction,
    normalize_band_note_technique,
    parse_chord_symbol,
)
from app.step4_omr.copista_draft import (
    check_strict_local_fastpath,
    classify_unit_density_tier,
    is_drum_kit_job,
    is_tab_only_job,
    is_tab_pair_job,
    run_step4a,
)
from app.step4_omr.schema import (
    StaffPrior,
    Step4UnitJob,
    default_tab_tuning,
    pitch_to_midi,
    tab_string_fret_to_midi,
)
from app.step4_omr.agent_bridge import cmd_compile, cmd_prepare, cmd_verify
from app.step4_omr.ghost_reviewer import _build_arithmetic_hints, _build_ghost_repair_prompt
from app.step4_omr.pipeline import compile_preview_musicxml
from app.step4_omr.verifier import verify_measure
from app.step4_omr.vlm_reader import (
    _build_window_prompt,
    build_track_and_band_prompt_addenda,
    merge_strip_and_single_bar_measure,
)
from app.step4_omr.xml_compiler import build_multipart_musicxml, build_musicxml


class TestStep4BandSemantics(unittest.TestCase):
    def test_parse_chord_symbol_rock_jazz_japanese(self) -> None:
        p1 = parse_chord_symbol("Em-6")
        self.assertIsNotNone(p1)
        self.assertEqual(p1["root_step"], "E")
        self.assertEqual(p1["kind"], "minor")
        self.assertTrue(any(d["value"] == 6 and d["alter"] == -1 for d in p1["degrees"]))

        p1b = parse_chord_symbol("Em6")
        self.assertIsNotNone(p1b)
        self.assertEqual(p1b["kind"], "minor-sixth")

        p2 = parse_chord_symbol("E7+9")
        self.assertIsNotNone(p2)
        self.assertEqual(p2["kind"], "dominant")
        self.assertTrue(any(d["value"] == 9 and d["alter"] == 1 for d in p2["degrees"]))

        p3 = parse_chord_symbol("Cm7-5")
        self.assertIsNotNone(p3)
        self.assertEqual(p3["root_step"], "C")
        self.assertEqual(p3["kind"], "half-diminished")

        p4 = parse_chord_symbol("F△7")
        self.assertIsNotNone(p4)
        self.assertEqual(p4["kind"], "major-seventh")

        p5 = parse_chord_symbol("D/F#")
        self.assertIsNotNone(p5)
        self.assertEqual(p5["root_step"], "D")
        self.assertEqual(p5["bass_step"], "F")
        self.assertEqual(p5["bass_alter"], 1)

        p5b = parse_chord_symbol("Gm(onBb)")
        self.assertIsNotNone(p5b)
        self.assertEqual(p5b["root_step"], "G")
        self.assertEqual(p5b["kind"], "minor")
        self.assertEqual(p5b["bass_step"], "B")
        self.assertEqual(p5b["bass_alter"], -1)

        p6 = parse_chord_symbol("E5")
        self.assertIsNotNone(p6)
        self.assertEqual(p6["kind"], "power")

        p7 = parse_chord_symbol("N.C.")
        self.assertIsNotNone(p7)
        self.assertEqual(p7["kind"], "none")

        self.assertIsNone(parse_chord_symbol("Guitar solo"))
        self.assertIsNone(parse_chord_symbol("Allegro"))

    def test_normalize_band_direction_and_note_techniques(self) -> None:
        d_pm = normalize_band_direction({"type": "words", "text": "P.M."})
        self.assertEqual(d_pm.get("play_mute"), "palm")
        self.assertTrue(d_pm.get("dashes_hint"))

        d_jp_pm = normalize_band_direction({"type": "words", "text": "ブリッジ・ミュート"})
        self.assertEqual(d_jp_pm.get("play_mute"), "palm")

        d_sw = normalize_band_direction({"type": "words", "text": "Swing"})
        self.assertEqual(d_sw.get("sound_swing"), {"first": 2, "second": 1, "swing_type": "eighth"})

        d_st = normalize_band_direction({"type": "words", "text": "Straight 8ths"})
        self.assertEqual(d_st.get("sound_swing"), {"straight": True})

        d_hm = normalize_band_direction({"type": "words", "text": "in Harmon (no stem)"})
        self.assertEqual(d_hm.get("play_mute"), "harmon-no-stem")

        d_op = normalize_band_direction({"type": "words", "text": "open"})
        self.assertEqual(d_op.get("play_mute"), "off")

        d_dist = normalize_band_direction({"type": "words", "text": "Dist."})
        self.assertEqual(d_dist.get("timbre_key"), "distortion")
        self.assertEqual(d_dist.get("gm_program"), 31)

        d_pass = normalize_band_direction({"type": "words", "text": "2,4,6x"})
        self.assertEqual(d_pass.get("time_only"), "2,4,6")

        d_ds = normalize_band_direction({"type": "words", "text": "D.S. al Coda"})
        self.assertEqual(d_ds.get("nav_kind"), "dalsegno")

        self.assertEqual(normalize_band_note_technique("C")[0]["kind"], "bend")
        self.assertEqual(normalize_band_note_technique("C")[0]["bend_alter"], 2.0)
        self.assertEqual(normalize_band_note_technique("H.C.")[0]["bend_alter"], 1.0)
        self.assertEqual(normalize_band_note_technique("H")[0]["kind"], "hammer-on")
        self.assertEqual(normalize_band_note_technique("P")[0]["kind"], "pull-off")
        self.assertEqual(normalize_band_note_technique("S")[0]["kind"], "slide")
        self.assertEqual(normalize_band_note_technique("ブラッシング")[0]["value"], "x")
        self.assertEqual(normalize_band_note_technique("N.H.")[0]["kind"], "harmonic")


class TestStep4UniversalCompiler(unittest.TestCase):
    def test_compile_tab_pair_harmonies_timbre_mute_and_measure_style(self) -> None:
        spec = {
            "part_id": "P1",
            "part_name": "Electric Guitar",
            "metadata": {"title": "Band Test", "part_name": "Electric Guitar", "midi_program": 28},
            "n_staves": 2,
            "staves": [
                {"clef": "G2", "key_fifths": 1, "staff_lines": 5},
                {"clef": "TAB", "key_fifths": 1, "staff_lines": 6, "staff_type": "tab", "capo": 2},
            ],
            "transpose": {"diatonic": 0, "chromatic": 0, "octave_change": -1},
            "measures": [
                {
                    "global_m": 1,
                    "time_sig": "4/4",
                    "header_directions": [
                        {"type": "rehearsal", "text": "A"},
                        {"type": "words", "text": "Swing"},
                        {"type": "words", "text": "Dist."},
                        {"type": "words", "text": "P.M."},
                    ],
                    "harmonies": [
                        {"chord": "Em-6", "beat": 1},
                        {"chord": "E7+9", "beat": 3},
                    ],
                    "voices": [
                        {
                            "voice": 1,
                            "default_staff": 1,
                            "events": [
                                {"kind": "note", "pitch": "E3", "type": "quarter", "arpeggiate": "up"},
                                {"kind": "note", "pitch": "G3", "type": "quarter", "band_techniques": ["C"]},
                                {"kind": "note", "pitch": "A3", "type": "quarter", "band_techniques": ["H"]},
                                {"kind": "note", "pitch": "B3", "type": "quarter", "band_techniques": ["ブラッシング"], "cue": True, "time_only": "2"},
                            ],
                        },
                        {
                            "voice": 5,
                            "default_staff": 2,
                            "events": [
                                {"kind": "note", "pitch": "E2", "type": "quarter", "string": 6, "fret": 0},
                                {"kind": "note", "pitch": "G2", "type": "quarter", "string": 6, "fret": 3, "band_techniques": ["C"]},
                                {"kind": "note", "pitch": "A2", "type": "quarter", "string": 5, "fret": 0, "band_techniques": ["S"]},
                                {"kind": "note", "pitch": "B2", "type": "quarter", "string": 5, "fret": 2, "band_techniques": ["vib."]},
                            ],
                        },
                    ],
                },
                {
                    "global_m": 2,
                    "header_directions": [
                        {"type": "words", "text": "Clean"},
                        {"type": "words", "text": "open"},
                    ],
                    "measure_repeat": 1,
                    "voices": [
                        {"voice": 1, "default_staff": 1, "events": [{"kind": "note", "pitch": "E3", "type": "whole"}]},
                        {"voice": 5, "default_staff": 2, "events": [{"kind": "note", "pitch": "E2", "type": "whole", "string": 6, "fret": 0}]},
                    ],
                },
                {
                    "global_m": 3,
                    "measure_repeat": "stop",
                    "slash_notation": "start_no_stems",
                    "voices": [
                        {"voice": 1, "default_staff": 1, "events": [{"kind": "note", "pitch": "B4", "type": "whole"}]},
                        {"voice": 5, "default_staff": 2, "events": [{"kind": "measure_rest", "staff": 2}]},
                    ],
                },
            ],
        }

        xml_str, report = build_musicxml(spec)
        self.assertEqual(report["status"], "OK", f"Report not OK: {report}")
        self.assertEqual(report["dtd_order_violations"], 0)

        root = ET.fromstring(xml_str)
        # TAB staff-details & tuning
        sd2 = root.find(".//attributes/staff-details[@number='2']")
        self.assertIsNotNone(sd2)
        self.assertEqual(sd2.findtext("staff-lines"), "6")
        self.assertEqual(sd2.findtext("capo"), "2")
        tunings = sd2.findall("staff-tuning")
        self.assertEqual(len(tunings), 6)
        self.assertEqual((tunings[0].get("line"), tunings[0].findtext("tuning-step"), tunings[0].findtext("tuning-octave")), ("1", "E", "2"))
        self.assertEqual((tunings[5].get("line"), tunings[5].findtext("tuning-step"), tunings[5].findtext("tuning-octave")), ("6", "E", "4"))

        # Harmonies (beat 1 + beat 3 with offset)
        harmonies = root.findall(".//measure[@number='1']/harmony")
        self.assertEqual(len(harmonies), 2)
        self.assertEqual(harmonies[0].findtext("kind"), "minor")
        self.assertEqual(harmonies[0].findtext("degree/degree-value"), "6")
        self.assertEqual(harmonies[0].findtext("degree/degree-alter"), "-1")
        self.assertEqual(harmonies[1].findtext("kind"), "dominant")
        self.assertIsNotNone(harmonies[1].find("offset"))

        # Swing, Timbre instruments, Palm mute, Bend, Hammer-on, Slide, Cue, Measure-style
        self.assertIsNotNone(root.find(".//sound/swing/first"))
        self.assertIsNotNone(root.find(".//score-instrument[@id='P1-T_distortion']"))
        self.assertIsNotNone(root.find(".//score-instrument[@id='P1-T_clean']"))
        self.assertIsNotNone(root.find(".//measure[@number='1']/note/instrument[@id='P1-T_distortion']"))
        self.assertIsNotNone(root.find(".//measure[@number='2']/note/instrument[@id='P1-T_clean']"))
        self.assertEqual(root.findtext(".//measure[@number='1']/note/play/mute"), "palm")
        self.assertEqual(root.findtext(".//measure[@number='2']/note/play/mute"), "off")
        self.assertEqual(root.findtext(".//bend/bend-alter"), "2")
        self.assertIsNotNone(root.find(".//hammer-on"))
        self.assertIsNotNone(root.find(".//slide"))
        self.assertIsNotNone(root.find(".//note/cue"))
        self.assertIsNotNone(root.find(".//note[@time-only='2']"))
        self.assertEqual(root.findtext(".//measure[@number='2']//measure-style/measure-repeat"), "1")
        self.assertEqual(root.find(".//measure[@number='3']//measure-style/slash").get("use-stems"), "no")

    def test_compile_drum_kit_gm_channel10(self) -> None:
        spec = {
            "part_id": "P1",
            "part_name": "Drum Kit",
            "staff_type": "drum-kit",
            "is_unpitched": True,
            "metadata": {"title": "Drums Test", "part_name": "Drum Kit"},
            "measures": [
                {
                    "global_m": 1,
                    "time_sig": "4/4",
                    "header_directions": [{"type": "segno"}],
                    "voices": [
                        {
                            "voice": 1,
                            "default_staff": 1,
                            "events": [
                                {"kind": "note", "drum_piece": "crash_cymbal_1", "type": "quarter", "stem": "up"},
                                {"kind": "note", "drum_piece": "snare", "type": "quarter", "stem": "up"},
                                {"kind": "note", "drum_piece": "closed_hihat", "type": "quarter", "stem": "up"},
                                {"kind": "note", "drum_piece": "snare", "type": "quarter", "stem": "up"},
                            ],
                        },
                        {
                            "voice": 2,
                            "default_staff": 1,
                            "events": [
                                {"kind": "note", "drum_piece": "bass_drum", "type": "half", "stem": "down"},
                                {"kind": "note", "drum_piece": "pedal_hihat", "type": "half", "stem": "down"},
                            ],
                        },
                    ],
                }
            ],
        }

        xml_str, report = build_musicxml(spec)
        self.assertEqual(report["status"], "OK", f"Drum report not OK: {report}")
        self.assertEqual(report["dtd_order_violations"], 0)

        root = ET.fromstring(xml_str)
        # MusicXML 4.0 <midi-unpitched> is strictly 1-based (GM 0..127 + 1)
        unp_midis = sorted(int(el.text) for el in root.findall(".//midi-instrument/midi-unpitched"))
        self.assertEqual(unp_midis, [37, 39, 43, 45, 50])
        self.assertEqual(root.findtext(".//score-instrument[@id='P1-D36']/instrument-sound"), "drum.bass-drum")
        self.assertEqual(root.findtext(".//score-instrument[@id='P1-D38']/instrument-sound"), "drum.snare-drum")
        # Drum kit stays 5-line (no <staff-lines>1</staff-lines>)
        self.assertIsNone(root.find(".//staff-details/staff-lines"))
        # Crash & hi-hat get x notehead and valid <instrument>
        self.assertIsNotNone(root.find(".//note/instrument[@id='P1-D49']"))
        self.assertIsNotNone(root.find(".//note/instrument[@id='P1-D36']"))
        self.assertGreaterEqual(len(root.findall(".//note/notehead[.='x']")), 3)
        self.assertIsNotNone(root.find(".//direction-type/segno"))

    def test_multipart_barline_sync(self) -> None:
        p1 = {
            "part_id": "P1",
            "part_name": "Vocal",
            "measures": [
                {
                    "global_m": 1,
                    "time_sig": "4/4",
                    "left_barline": {"bar_style": "heavy-light", "repeat": "forward", "ending": {"number": "1", "type": "start"}},
                    "right_barline": {"bar_style": "light-heavy", "repeat": "backward", "ending": {"number": "1", "type": "stop"}},
                    "voices": [{"voice": 1, "default_staff": 1, "events": [{"kind": "note", "pitch": "C5", "type": "whole"}]}],
                }
            ],
        }
        p2 = {
            "part_id": "P2",
            "part_name": "Drum Kit",
            "staff_type": "drum-kit",
            "is_unpitched": True,
            "measures": [
                {
                    "global_m": 1,
                    "time_sig": "4/4",
                    "right_barline": "regular",
                    "voices": [{"voice": 1, "default_staff": 1, "events": [{"kind": "note", "drum_piece": "snare", "type": "whole"}]}],
                }
            ],
        }
        xml_str, report = build_multipart_musicxml({"title": "Sync Test"}, [p1, p2])
        self.assertEqual(report["status"], "OK", f"Multipart report: {report}")
        self.assertEqual(report["dtd_order_violations"], 0)
        root = ET.fromstring(xml_str)
        p2_fwd = root.find(".//part[@id='P2']/measure[@number='1']/barline[@location='left']/repeat[@direction='forward']")
        p2_bwd = root.find(".//part[@id='P2']/measure[@number='1']/barline[@location='right']/repeat[@direction='backward']")
        self.assertIsNotNone(p2_fwd)
        self.assertIsNotNone(p2_bwd)


class TestStep4RoutingAndVerifier(unittest.TestCase):
    def test_step4a_bypasses_copista_on_drum_kit_and_tab(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rd = Path(td)
            clean_png = rd / "p01_s01_u01_clean.png"
            im = Image.new("RGB", (600, 140), (255, 255, 255))
            dr = ImageDraw.Draw(im)
            for i in range(5):
                y = 40 + i * 12
                dr.line([(20, y), (580, y)], fill=(0, 0, 0), width=1)
            dr.ellipse([(150, 50), (164, 62)], fill=(0, 0, 0))
            im.save(clean_png)

            common_kw = dict(
                layout_run_id="test_run",
                source_roster_revision="rev1",
                page_no=1,
                system_idx=1,
                unit_kind="single",
                players=1,
                transposition_segments=[],
                is_grand=False,
                all_rest=False,
                global_m_start=1,
                global_m_end=1,
                measure_boxes=[[20.0, 580.0]],
                barline_xs=[20.0, 580.0],
                concert_key_fifths_prior=0,
                time_signatures_prior=[{"bar_in_system": 1, "value": "4/4"}],
                tempos_prior=[],
                rehearsal_marks_prior=[],
                inline_changes=[],
                clean_path=clean_png,
                ghost_path=clean_png,
                clean_bbox_px=[0.0, 0.0, 600.0, 140.0],
                ghost_bbox_px=[0.0, 0.0, 600.0, 140.0],
                roi_bbox_px=[0.0, 0.0, 600.0, 140.0],
                barline_trust="high",
                unit_trust="high",
                doubts=[],
                windows=[],
                band_extension=True,
            )

            drum_job = Step4UnitJob(
                unit_key="p01_s01_u01",
                unit_idx=1,
                track_ids=["t_drum"],
                canonical_instrument="Drum Kit",
                label_zh="架子鼓",
                staff_type="drum-kit",
                is_unpitched=True,
                staves=[StaffPrior(staff_local_idx=1, staff_id="s1", x0=20.0, x1=580.0, y0=40.0, y1=88.0, sp=12.0, clef="perc", key_fifths=0, staff_lines=5)],
                **common_kw,
            )

            self.assertTrue(is_drum_kit_job(drum_job))
            self.assertFalse(is_tab_only_job(drum_job))
            self.assertFalse(is_tab_pair_job(drum_job))

            with mock.patch("app.copista_adapter._get_evidence_model", side_effect=AssertionError("Copista-28m must NOT be loaded for Drum Kit!")):
                doc, _stats = run_step4a(rd, [drum_job], force=True)

            u_rec = doc["units"][0]
            self.assertEqual(u_rec["draft_mode"], "drum_kit_vlm_direct")
            self.assertEqual(u_rec["recommended_tier"], "dense")
            self.assertFalse(u_rec["eco_local_eligible"])
            self.assertEqual(len(u_rec["reading_windows"]), 1)
            self.assertTrue(Path(u_rec["reading_windows"][0]["anchored_path"]).exists())

            # Pure TAB bypass check
            tab_job = Step4UnitJob(
                unit_key="p01_s01_u02",
                unit_idx=2,
                track_ids=["t_tab"],
                canonical_instrument="Electric Guitar",
                label_zh="电吉他 TAB",
                staff_type="tab",
                is_unpitched=False,
                staves=[StaffPrior(staff_local_idx=1, staff_id="s2", x0=20.0, x1=580.0, y0=30.0, y1=90.0, sp=12.0, clef="TAB", key_fifths=0, staff_lines=6)],
                tab_lines=6,
                **common_kw,
            )
            self.assertTrue(is_tab_only_job(tab_job))
            self.assertFalse(check_strict_local_fastpath(tab_job, [{"density": {"note_count": 0}}]))
            self.assertEqual(classify_unit_density_tier(tab_job, {1: {"note_count": 0, "ink_ratio_corridor": 0.1}})[0], "dense")

            with mock.patch("app.copista_adapter._get_evidence_model", side_effect=AssertionError("Copista-28m must NOT be loaded for pure TAB!")):
                doc2, _ = run_step4a(rd, [tab_job], force=True)
            self.assertEqual(doc2["units"][0]["draft_mode"], "tab_vlm_direct")

    def test_step4c_tab_math_cross_check_and_drum_chord_validation(self) -> None:
        g_tun = default_tab_tuning(6, "Electric Guitar")
        self.assertEqual(tab_string_fret_to_midi(6, 0, g_tun), pitch_to_midi("E2"))
        self.assertEqual(tab_string_fret_to_midi(1, 0, g_tun), pitch_to_midi("E4"))
        self.assertEqual(tab_string_fret_to_midi(3, 2, g_tun), pitch_to_midi("A3"))

        b_tun = default_tab_tuning(4, "Electric Bass")
        self.assertEqual(tab_string_fret_to_midi(4, 0, b_tun), pitch_to_midi("E1"))
        self.assertEqual(tab_string_fret_to_midi(1, 5, b_tun), pitch_to_midi("C3"))

        # Paired 5-line (written E3 = sounding E2) + TAB (string 6, fret 0 = E2): exact match!
        m_ok = {
            "global_m": 1,
            "time_sig": "4/4",
            "harmonies": ["Em-6"],
            "voices": [
                {"voice": 1, "default_staff": 1, "events": [{"kind": "note", "pitch": "E3", "type": "whole"}]},
                {"voice": 5, "default_staff": 2, "events": [{"kind": "note", "pitch": "E2", "type": "whole", "string": 6, "fret": 0}]},
            ],
        }
        v_ok = verify_measure(
            m_ok,
            active_ts_str="4/4",
            n_staves=2,
            is_unpitched=False,
            barline_trust="high",
            unit_trust="high",
            is_tab_pair=True,
            tab_lines=6,
            part_name="Electric Guitar",
        )
        self.assertEqual(v_ok["hard_errors"], 0)
        self.assertEqual(v_ok["status"], "ok")

        # Paired 5-line (written F3) vs TAB (string 6, fret 0 = E2): MUST catch mathematical conflict!
        m_bad_pair = {
            "global_m": 1,
            "time_sig": "4/4",
            "voices": [
                {"voice": 1, "default_staff": 1, "events": [{"kind": "note", "pitch": "F3", "type": "whole"}]},
                {"voice": 5, "default_staff": 2, "events": [{"kind": "note", "pitch": "E2", "type": "whole", "string": 6, "fret": 0}]},
            ],
        }
        v_bad = verify_measure(
            m_bad_pair,
            active_ts_str="4/4",
            n_staves=2,
            is_unpitched=False,
            barline_trust="high",
            unit_trust="high",
            is_tab_pair=True,
            tab_lines=6,
            part_name="Electric Guitar",
        )
        self.assertGreaterEqual(v_bad["hard_errors"], 1)
        self.assertTrue(any(it["code"] == "tab_pair_pitch_mismatch" for it in v_bad["issues"]))
        self.assertTrue(v_bad["needs_ghost_review"])

        # Out-of-bounds string=7 + invalid chord string
        m_bad_bounds = {
            "global_m": 1,
            "time_sig": "4/4",
            "harmonies": ["Play loudly"],
            "voices": [
                {"voice": 1, "default_staff": 1, "events": [{"kind": "note", "pitch": "E2", "type": "whole", "string": 7, "fret": 0}]},
            ],
        }
        v_bnd = verify_measure(
            m_bad_bounds,
            active_ts_str="4/4",
            n_staves=1,
            is_unpitched=False,
            barline_trust="high",
            unit_trust="high",
            tab_lines=6,
            part_name="Electric Guitar",
        )
        self.assertTrue(any(it["code"] == "invalid_tab_position" for it in v_bnd["issues"]))
        self.assertTrue(any(it["code"] == "invalid_chord_symbol" for it in v_bnd["issues"]))

        # Drum kit: valid piece passes, unknown piece emits soft warning without false invalid_pitch
        m_drum = {
            "global_m": 1,
            "time_sig": "4/4",
            "voices": [
                {
                    "voice": 1,
                    "default_staff": 1,
                    "events": [
                        {"kind": "note", "drum_piece": "snare", "type": "half"},
                        {"kind": "note", "drum_piece": "laser_cannon", "type": "half"},
                    ],
                }
            ],
        }
        v_dr = verify_measure(
            m_drum,
            active_ts_str="4/4",
            n_staves=1,
            is_unpitched=True,
            barline_trust="high",
            unit_trust="high",
            is_drum_kit=True,
        )
        self.assertEqual(v_dr["hard_errors"], 0)
        self.assertTrue(any(it["code"] == "unknown_drum_piece" for it in v_dr["issues"]))


class TestStep4Phase43PromptsAndPipeline(unittest.TestCase):
    def _make_job(self, **overrides):
        base = dict(
            layout_run_id="test_run",
            source_roster_revision="rev1",
            unit_key="p01_s01_u01",
            page_no=1,
            system_idx=1,
            unit_idx=1,
            track_ids=["P01"],
            canonical_instrument="Violin",
            label_zh="小提琴",
            unit_kind="single",
            staff_type="5-line",
            players=1,
            transposition_segments=[],
            is_grand=False,
            is_unpitched=False,
            all_rest=False,
            staves=[StaffPrior(staff_local_idx=1, staff_id="s1", x0=20.0, x1=580.0, y0=40.0, y1=88.0, sp=12.0, clef="G2", key_fifths=0, staff_lines=5)],
            global_m_start=1,
            global_m_end=1,
            measure_boxes=[[20.0, 580.0]],
            barline_xs=[20.0, 580.0],
            concert_key_fifths_prior=0,
            time_signatures_prior=[{"bar_in_system": 1, "value": "4/4"}],
            tempos_prior=[],
            rehearsal_marks_prior=[],
            inline_changes=[],
            clean_path=Path("dummy_clean.png"),
            ghost_path=Path("dummy_ghost.png"),
            clean_bbox_px=[0.0, 0.0, 600.0, 140.0],
            ghost_bbox_px=[0.0, 0.0, 600.0, 140.0],
            roi_bbox_px=[0.0, 0.0, 600.0, 140.0],
            barline_trust="high",
            unit_trust="high",
            doubts=[],
            windows=[],
            is_tab_pair=False,
            tab_lines=0,
            band_extension=False,
        )
        base.update(overrides)
        return Step4UnitJob(**base)

    def test_three_tier_prompt_isolation_zero_pollution_on_classical(self) -> None:
        # Classical Violin (band_extension=False): gets Tier 1 universal shorthand ONLY — ZERO Drum/TAB/Band/Jazz tokens!
        vln_job = self._make_job(canonical_instrument="Violin", label_zh="小提琴", band_extension=False)
        p_vln = build_track_and_band_prompt_addenda(vln_job)
        self.assertIn("UNIVERSAL SHORTHAND", p_vln)
        self.assertNotIn("DRUM KIT", p_vln)
        self.assertNotIn("TAB", p_vln)
        self.assertNotIn("BAND TOP-STAFF CHORD SYMBOLS", p_vln)
        self.assertNotIn("JAZZ BRASS", p_vln)
        self.assertNotIn("JAPANESE BAND DRUM PRIOR", p_vln)

        # Drum Kit in Band mode: gets GM Drum Kit + Japanese F4 prior, NO TAB prompt
        drum_job = self._make_job(
            unit_idx=5,
            canonical_instrument="Drum Kit",
            label_zh="架子鼓",
            staff_type="drum-kit",
            is_unpitched=True,
            band_extension=True,
            staves=[StaffPrior(staff_local_idx=1, staff_id="s5", x0=20.0, x1=580.0, y0=40.0, y1=88.0, sp=12.0, clef="perc", key_fifths=0, staff_lines=5)],
        )
        p_dr = build_track_and_band_prompt_addenda(drum_job)
        self.assertIn("DRUM KIT (5-LINE GM CHANNEL-10)", p_dr)
        self.assertIn("JAPANESE BAND DRUM PRIOR", p_dr)
        self.assertNotIn("BAND TOP-STAFF CHORD SYMBOLS", p_dr)  # unit_idx=5 != 1

        # Top-staff Vocal in Band mode: gets mandatory chord symbols even on whole-rest bars
        voc_job = self._make_job(unit_idx=1, canonical_instrument="Vocal", label_zh="人声", band_extension=True)
        p_voc = build_track_and_band_prompt_addenda(voc_job)
        self.assertIn("BAND TOP-STAFF CHORD SYMBOLS", p_voc)

        # 5-line + 6-line TAB pair: gets lockstep math prompt
        tab_job = self._make_job(
            unit_idx=3,
            canonical_instrument="Electric Guitar",
            label_zh="电吉他",
            is_tab_pair=True,
            tab_lines=6,
            band_extension=True,
            staves=[
                StaffPrior(staff_local_idx=1, staff_id="s3", x0=20.0, x1=580.0, y0=40.0, y1=88.0, sp=12.0, clef="G2", key_fifths=1, staff_lines=5),
                StaffPrior(staff_local_idx=2, staff_id="s4", x0=20.0, x1=580.0, y0=100.0, y1=160.0, sp=12.0, clef="TAB", key_fifths=1, staff_lines=6),
            ],
        )
        p_tab = build_track_and_band_prompt_addenda(tab_job)
        self.assertIn("5-LINE + 6-LINE TAB PAIR", p_tab)
        self.assertIn("MATHEMATICALLY CROSS-CHECK EVERY BEAT", p_tab)

        # Jazz Trumpet in Band mode: gets jazz articulations & mutes
        tpt_job = self._make_job(unit_idx=2, canonical_instrument="Trumpet", label_zh="小号", band_extension=True)
        p_tpt = build_track_and_band_prompt_addenda(tpt_job)
        self.assertIn("JAZZ BRASS/HORN ARTICULATIONS & MUTES", p_tpt)

        # Window prompt for Drum Kit explains that Copista-28m anchors are intentionally disabled
        wp = _build_window_prompt(
            drum_job,
            {"measures_in_window": [{"global_m": 1, "bar_in_system": 1}]},
            {},
            {"time_sig": "4/4", "staves": [{"staff": 1, "clef": "perc", "fifths": 0}]},
            dual_image=True,
        )
        self.assertIn("intentionally disabled for Drum Kit/TAB", wp)

    def test_ghost_tab_conflict_hint_and_max_fusion_harmonies(self) -> None:
        tab_job = self._make_job(
            canonical_instrument="Electric Guitar",
            is_tab_pair=True,
            tab_lines=6,
            band_extension=True,
            staves=[
                StaffPrior(staff_local_idx=1, staff_id="s1", x0=20.0, x1=580.0, y0=40.0, y1=88.0, sp=12.0, clef="G2", key_fifths=0, staff_lines=5),
                StaffPrior(staff_local_idx=2, staff_id="s2", x0=20.0, x1=580.0, y0=100.0, y1=160.0, sp=12.0, clef="TAB", key_fifths=0, staff_lines=6),
            ],
        )
        ver = {"issues": [{"code": "tab_pair_pitch_mismatch", "severity": "hard"}], "voice_beats": []}
        hints = _build_arithmetic_hints(ver, "high")
        self.assertTrue(any("TAB MATHEMATICAL CONFLICT" in h for h in hints))

        gp = _build_ghost_repair_prompt(tab_job, {"global_m": 1, "bar_in_system": 1, "voices": []}, ver, [])
        self.assertIn("TAB string/fret/band_techniques", gp)
        self.assertIn("5-LINE + 6-LINE TAB PAIR", gp)

        # Max-mode fusion preserves harmonies & measure_repeat when Pass 1 captured them and Pass 2 omitted them
        strip_m = {
            "global_m": 1,
            "bar_in_system": 1,
            "time_sig": "4/4",
            "harmonies": [{"chord": "Em-6", "beat": 1}],
            "measure_repeat": 1,
            "voices": [{"voice": 1, "default_staff": 1, "events": [{"kind": "note", "pitch": "E4", "type": "whole"}]}],
        }
        single_m = {
            "global_m": 1,
            "bar_in_system": 1,
            "time_sig": "4/4",
            "voices": [{"voice": 1, "default_staff": 1, "events": [{"kind": "note", "pitch": "E4", "type": "whole"}]}],
        }
        merged = merge_strip_and_single_bar_measure(strip_m, single_m, "4/4")
        self.assertEqual(merged.get("harmonies"), [{"chord": "Em-6", "beat": 1}])
        self.assertEqual(merged.get("measure_repeat"), 1)

    def test_compile_preview_musicxml_preserves_tab_pair_and_drum_kit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            gtr_job = self._make_job(
                unit_key="p01_s01_u01",
                unit_idx=1,
                track_ids=["P01"],
                canonical_instrument="Electric Guitar",
                label_zh="电吉他",
                staff_type="5-line",
                is_tab_pair=True,
                tab_lines=6,
                band_extension=True,
                staves=[
                    StaffPrior(staff_local_idx=1, staff_id="s1", x0=20.0, x1=580.0, y0=40.0, y1=88.0, sp=12.0, clef="G2", key_fifths=1, staff_lines=5),
                    StaffPrior(staff_local_idx=2, staff_id="s2", x0=20.0, x1=580.0, y0=100.0, y1=160.0, sp=12.0, clef="TAB", key_fifths=1, staff_lines=6),
                ],
            )
            drum_job = self._make_job(
                unit_key="p01_s01_u02",
                unit_idx=2,
                track_ids=["P02"],
                canonical_instrument="Drum Kit",
                label_zh="架子鼓",
                staff_type="drum-kit",
                is_unpitched=True,
                band_extension=True,
                staves=[StaffPrior(staff_local_idx=1, staff_id="s3", x0=20.0, x1=580.0, y0=180.0, y1=228.0, sp=12.0, clef="perc", key_fifths=0, staff_lines=5)],
            )
            step2 = {
                "metadata": {"title": "Band Pipeline Test", "composer_visible": "Test"},
                "tracks": [
                    {"track_id": "P01", "name": "Electric Guitar", "family": "plucked"},
                    {"track_id": "P02", "name": "Drum Kit", "family": "percussion"},
                ],
            }
            # Even if 4a accidentally reported detected_clef='F4' on staff 2, pipeline MUST keep TAB clef locked!
            step4a_doc = {
                "units": [
                    {
                        "unit_key": "p01_s01_u01",
                        "staves_matched": [
                            {"staff_local_idx": 1, "detected_clef": "G2"},
                            {"staff_local_idx": 2, "detected_clef": "F4"},
                        ],
                    },
                    {"unit_key": "p01_s01_u02", "staves_matched": [{"staff_local_idx": 1, "detected_clef": None}]},
                ]
            }
            step4c_doc = {
                "units": [
                    {
                        "unit_key": "p01_s01_u01",
                        "measures": [
                            {
                                "global_m": 1,
                                "bar_in_system": 1,
                                "time_sig": "4/4",
                                "harmonies": [{"chord": "Em-6", "beat": 1}],
                                "voices": [
                                    {"voice": 1, "default_staff": 1, "events": [{"kind": "note", "pitch": "E3", "type": "whole", "staff": 1}]},
                                    {"voice": 5, "default_staff": 2, "events": [{"kind": "note", "pitch": "E2", "type": "whole", "staff": 2, "string": 6, "fret": 0}]},
                                ],
                            }
                        ],
                    },
                    {
                        "unit_key": "p01_s01_u02",
                        "measures": [
                            {
                                "global_m": 1,
                                "bar_in_system": 1,
                                "time_sig": "4/4",
                                "voices": [
                                    {"voice": 1, "default_staff": 1, "events": [{"kind": "note", "drum_piece": "snare", "type": "whole", "staff": 1}]},
                                ],
                            }
                        ],
                    },
                ]
            }
            outs = compile_preview_musicxml(step2, [gtr_job, drum_job], step4c_doc, out_dir, step4a_doc=step4a_doc)
            full_out = next(o for o in outs if o["track_key"] == "FULL_SCORE")
            self.assertEqual(full_out["report"]["status"], "OK")
            self.assertEqual(full_out["report"]["dtd_order_violations"], 0)
            root = ET.fromstring(Path(full_out["xml_path"]).read_text(encoding="utf-8"))
            self.assertEqual(root.findtext(".//part[@id='P01']//clef[@number='2']/sign"), "TAB")
            self.assertEqual(root.findtext(".//part[@id='P01']//staff-details[@number='2']/staff-lines"), "6")
            self.assertEqual(root.findtext(".//part[@id='P01']//harmony/kind"), "minor")
            self.assertEqual(root.findtext(".//score-part[@id='P02']/midi-instrument/midi-unpitched"), "39")

    def test_tuplet_brackets_rest_alignment_and_canonical_instrument_names(self) -> None:
        # Verify: (1) pure beamed triplet gets bracket="no", (2) stem-up 6-tuplet ending in rest gets bracket="yes",
        # placement="above", and rest display-step/octave lifted to highest note (F5),
        # (3) canonical <instrument-name> strips score-label noise while <part-name> keeps score label.
        spec = {
            "part_id": "P1",
            "part_name": "Other (Alto Saxophone)",
            "metadata": {
                "title": "Tuplet & Inst Test",
                "part_name": "Other (Alto Saxophone)",
                "instrument_sound": "wind.reed.saxophone.alto",
                "midi_program": 66,
            },
            "measures": [
                {
                    "global_m": 1,
                    "time_sig": "2/4",
                    "voices": [
                        {
                            "voice": 1,
                            "default_staff": 1,
                            "events": [
                                # Beat 1: pure beamed 3:2 eighth triplet (no rests) -> bracket="no"
                                {"kind": "note", "pitch": "C5", "type": "eighth", "stem": "up", "tuplet": {"actual": 3, "normal": 2, "action": "start"}},
                                {"kind": "note", "pitch": "D5", "type": "eighth", "stem": "up", "tuplet": {"actual": 3, "normal": 2}},
                                {"kind": "note", "pitch": "E5", "type": "eighth", "stem": "up", "tuplet": {"actual": 3, "normal": 2, "action": "stop"}},
                                # Beat 2: 3:2 eighth triplet ending in rest -> bracket="yes", placement="above", rest lifted to F5
                                {"kind": "note", "pitch": "F5", "type": "eighth", "stem": "up", "tuplet": {"actual": 3, "normal": 2, "action": "start"}},
                                {"kind": "note", "pitch": "C5", "type": "eighth", "stem": "up", "tuplet": {"actual": 3, "normal": 2}},
                                {"kind": "rest", "type": "eighth", "tuplet": {"actual": 3, "normal": 2, "action": "stop"}},
                            ],
                        }
                    ],
                }
            ],
        }
        xml_str, rep = build_musicxml(spec)
        self.assertEqual(rep["status"], "OK", rep)
        self.assertEqual(rep["dtd_order_violations"], 0)
        root = ET.fromstring(xml_str)
        self.assertEqual(root.findtext(".//score-part[@id='P1']/part-name"), "Other (Alto Saxophone)")
        self.assertEqual(root.findtext(".//score-part[@id='P1']/score-instrument/instrument-name"), "Alto Saxophone")
        tups = root.findall(".//notations/tuplet[@type='start']")
        self.assertEqual(len(tups), 2)
        self.assertEqual(tups[0].get("bracket"), "no")
        self.assertEqual(tups[1].get("bracket"), "yes")
        self.assertEqual(tups[1].get("placement"), "above")
        rest_el = root.find(".//note/rest")
        self.assertIsNotNone(rest_el)
        self.assertEqual(rest_el.findtext("display-step"), "F")
        self.assertEqual(rest_el.findtext("display-octave"), "5")

    def test_agent_bridge_full_prepare_verify_ghost_compile_cycle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rd = Path(td)
            crops_dir = rd / "step3_crops"
            crops_dir.mkdir(parents=True, exist_ok=True)
            clean_png = crops_dir / "p01_s01_u01_clean.png"
            im = Image.new("RGB", (600, 140), (255, 255, 255))
            dr = ImageDraw.Draw(im)
            for i in range(5):
                y = 40 + i * 12
                dr.line([(20, y), (580, y)], fill=(0, 0, 0), width=1)
            dr.ellipse([(150, 50), (164, 62)], fill=(0, 0, 0))
            im.save(clean_png)

            drum_job = self._make_job(
                unit_key="p01_s01_u01",
                unit_idx=1,
                track_ids=["P01"],
                canonical_instrument="Drum Kit",
                label_zh="架子鼓",
                staff_type="drum-kit",
                is_unpitched=True,
                band_extension=True,
                global_m_start=2,
                global_m_end=2,
                clean_path=clean_png,
                ghost_path=clean_png,
                staves=[StaffPrior(staff_local_idx=1, staff_id="s1", x0=20.0, x1=580.0, y0=40.0, y1=88.0, sp=12.0, clef="perc", key_fifths=0, staff_lines=5)],
            )
            step2_mock = {
                "metadata": {"title": "Bridge Test", "composer_visible": "Test"},
                "tracks": [{"track_id": "P01", "name": "Drum Kit", "family": "percussion"}],
            }

            with mock.patch("app.step4_omr.agent_bridge.load_step4_jobs", return_value=(step2_mock, {}, [drum_job])), \
                 mock.patch("app.copista_adapter._get_evidence_model", side_effect=AssertionError("28m must not load for Drum Kit")):
                prep = cmd_prepare(rd, pages="1", force=True)
                self.assertEqual(prep["tasks_total"], 1)
                manifest = json.loads(Path(prep["manifest_path"]).read_text(encoding="utf-8"))
                task = manifest["tasks"][0]
                self.assertTrue(Path(task["prompt_path"]).exists())
                self.assertIn("DRUM KIT (5-LINE GM CHANNEL-10)", Path(task["prompt_path"]).read_text(encoding="utf-8"))

                # Write deliberately underfull 4b response on M2 (3 quarters instead of 4) so 4c triggers Ghost!
                Path(task["response_path"]).write_text(json.dumps({
                    "measures": [{
                        "global_m": 2,
                        "bar_in_system": 1,
                        "time_sig": "4/4",
                        "voices": [{"voice": 1, "default_staff": 1, "events": [
                            {"kind": "note", "drum_piece": "snare", "type": "half"},
                            {"kind": "note", "drum_piece": "hihat_closed", "type": "quarter"},
                        ]}],
                    }],
                    "exit_state": task["entry_state"],
                }, ensure_ascii=False), encoding="utf-8")

                ver_res = cmd_verify(rd, pages="1")
                self.assertEqual(ver_res["before_ghost_exact"], 0)
                self.assertEqual(ver_res["ghost_tasks_total"], 1)
                g_man = json.loads(Path(ver_res["ghost_manifest_path"]).read_text(encoding="utf-8"))
                gt = g_man["tasks"][0]
                self.assertTrue(Path(gt["ghost_image_path"]).exists())
                self.assertIn("beat_underfull", gt["issue_codes"])

                # Write Ghost repair fixing beat count to exact 4/4
                Path(gt["response_path"]).write_text(json.dumps({
                    "measure": {
                        "global_m": 2,
                        "bar_in_system": 1,
                        "time_sig": "4/4",
                        "voices": [{"voice": 1, "default_staff": 1, "events": [
                            {"kind": "note", "drum_piece": "snare", "type": "half"},
                            {"kind": "note", "drum_piece": "hihat_closed", "type": "half"},
                        ]}],
                    },
                    "repair_summary": "Fixed beat 3-4 duration from quarter to half.",
                }, ensure_ascii=False), encoding="utf-8")

                comp = cmd_compile(rd, pages="1")
                self.assertEqual(comp["ghost_repaired"], 1)
                self.assertEqual(comp["outputs"][0]["status"], "OK")
                self.assertEqual(comp["outputs"][0]["dtd_order_violations"], 0)
                self.assertEqual(comp["outputs"][0]["measures_beat_exact"], 1)


if __name__ == "__main__":
    unittest.main()
