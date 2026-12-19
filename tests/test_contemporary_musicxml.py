"""Regression tests for Common MusicXML 4.0 notation upgrades and Opt-In Contemporary Mode."""

from __future__ import annotations

import unittest
import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path

from app.agent_step4_cli import build_agent_full_pipeline_prompt, build_agent_handoff_prompt
from app.step4_omr.schema import StaffPrior, Step4UnitJob, event_quarters
from app.step4_omr.vlm_reader import (
    CONTEMPORARY_MUSICXML_PROMPT_ADDENDUM,
    build_track_and_band_prompt_addenda,
)
from app.step4_omr.xml_compiler import (
    ALL_MUSICXML4_ACCIDENTALS,
    VALID_ACCIDENTALS,
    build_musicxml,
)


def _make_dummy_job(*, band_extension: bool = False, contemporary_extension: bool = False) -> Step4UnitJob:
    return Step4UnitJob(
        unit_key="p001_s01_u01",
        layout_run_id="test_run",
        source_roster_revision=1,
        page_no=1,
        system_idx=1,
        unit_idx=1,
        unit_kind="single",
        staff_type="5-line",
        is_grand=False,
        is_unpitched=False,
        all_rest=False,
        label_zh="小提琴",
        canonical_instrument="Violin",
        players=["Violin"],
        track_ids=["t1"],
        transposition_segments=[],
        staves=[StaffPrior(staff_local_idx=1, staff_id=1, clef="G2", key_fifths=0, y0=10.0, y1=50.0, x0=10.0, x1=100.0, sp=10.0)],
        clean_path=Path("."),
        ghost_path=Path("."),
        clean_bbox_px=[0, 0, 100, 100],
        ghost_bbox_px=[0, 0, 100, 100],
        roi_bbox_px=[0, 0, 100, 100],
        barline_xs=[0.0, 100.0],
        measure_boxes=[[0.0, 100.0]],
        global_m_start=1,
        global_m_end=1,
        windows=[],
        time_signatures_prior=[],
        concert_key_fifths_prior=[],
        tempos_prior=[],
        rehearsal_marks_prior=[],
        inline_changes=[],
        doubts=[],
        barline_trust="normal",
        unit_trust="normal",
        band_extension=band_extension,
        contemporary_extension=contemporary_extension,
    )


class TestCommonAndContemporaryMusicXML(unittest.TestCase):
    def test_41_w3c_accidental_values_complete(self) -> None:
        self.assertEqual(len(VALID_ACCIDENTALS), 12)
        self.assertEqual(len(ALL_MUSICXML4_ACCIDENTALS), 41)

    def test_common_musicxml4_upgrades_zero_dtd_violations(self) -> None:
        spec = {
            "part_id": "P1",
            "part_name": "Harp & Strings",
            "n_staves": 1,
            "staves": [{"clef": "G2", "key_fifths": 0}],
            "measures": [
                {
                    "global_m": 1,
                    "time_sig": "4/4",
                    "header_directions": [
                        {"type": "harp_pedals", "pedals": ["Db", "C", "B", "E", "F#", "G", "A"]},
                        {"type": "principal_voice", "voice_type": "start", "symbol": "H"},
                        {"type": "string_mute", "mute_type": "on"},
                        {"type": "bracket", "bracket_type": "start", "line_type": "dashed", "line_end": "none", "text": "sul pont."},
                    ],
                    "voices": [
                        {
                            "voice": 1,
                            "default_staff": 1,
                            "events": [
                                {
                                    "kind": "note",
                                    "pitch": "C4",
                                    "type": "quarter",
                                    "ties": ["let-ring"],
                                    "non_arpeggiate": "bottom",
                                    "articulations": ["soft-accent"],
                                    "trill": "single",
                                    "ornament_accidental": "sharp",
                                    "accidental_mark": {"value": "flat", "placement": "above"},
                                    "technical": [
                                        {"type": "harmonic", "harmonic_type": "artificial", "harmonic_pitch": "touching-pitch"}
                                    ],
                                    "directions_before": [{"type": "damp"}],
                                },
                                {
                                    "kind": "note",
                                    "pitch": "G4",
                                    "type": "quarter",
                                    "chord": True,
                                    "non_arpeggiate": "top",
                                },
                                {
                                    "kind": "note",
                                    "pitch": "D4",
                                    "type": "quarter",
                                    "let_ring": True,
                                    "directions_before": [{"type": "damp_all"}],
                                },
                                {
                                    "kind": "note",
                                    "pitch": "E4",
                                    "type": "half",
                                    "directions_after": [
                                        {"type": "bracket", "bracket_type": "stop", "line_end": "down"},
                                        {"type": "principal_voice", "voice_type": "stop", "symbol": "none"},
                                        {"type": "string_mute", "mute_type": "off"},
                                    ],
                                },
                            ],
                        }
                    ],
                }
            ],
        }
        xml_str, report = build_musicxml(spec, normalize_playback_terms=False)
        self.assertEqual(report["dtd_order_violations"], 0)
        self.assertEqual(report["measures_beat_exact"], 1)
        root = ET.fromstring(xml_str)
        # Playback <tie> must NEVER contain let-ring; visual <tied> MUST keep let-ring!
        self.assertEqual(len(root.findall(".//tie[@type='let-ring']")), 0)
        self.assertEqual(len(root.findall(".//notations/tied[@type='let-ring']")), 2)
        self.assertEqual(len(root.findall(".//non-arpeggiate[@type='bottom']")), 1)
        self.assertEqual(len(root.findall(".//non-arpeggiate[@type='top']")), 1)
        self.assertEqual(len(root.findall(".//articulations/soft-accent")), 1)
        self.assertEqual(len(root.findall(".//ornaments/accidental-mark")), 1)
        self.assertEqual(len(root.findall(".//notations/accidental-mark")), 1)
        self.assertIsNotNone(root.find(".//harmonic/artificial"))
        self.assertIsNotNone(root.find(".//harmonic/touching-pitch"))
        self.assertEqual(len(root.findall(".//harp-pedals/pedal-tuning")), 7)
        self.assertIsNotNone(root.find(".//direction-type/damp"))
        self.assertIsNotNone(root.find(".//direction-type/damp-all"))
        self.assertIsNotNone(root.find(".//direction-type/principal-voice[@symbol='Hauptstimme']"))
        self.assertIsNotNone(root.find(".//direction-type/string-mute[@type='on']"))
        self.assertIsNotNone(root.find(".//direction-type/bracket[@type='start'][@line-type='dashed']"))
        self.assertIsNotNone(root.find(".//direction-type/bracket[@type='stop'][@line-end='down']"))

    def test_nested_tuplets_exact_duration_and_dtd(self) -> None:
        # 1 quarter beat filled by a 5:4 outer quintuplet of 16ths:
        # first 3 slots of the 5:4 are normal (3 * 1/5 beat = 3/5),
        # last 2 slots of the 5:4 contain a 3:2 inner triplet (3 notes * (1/4 * 4/5 * 2/3) = 3 * 2/15 = 2/5).
        # Total = 3/5 + 2/5 = 1 quarter beat exact!
        ev_inner = {
            "kind": "note",
            "pitch": "E4",
            "type": "16th",
            "tuplets": [
                {"actual": 5, "normal": 4, "number": 1},
                {"actual": 3, "normal": 2, "number": 2, "action": "start"},
            ],
        }
        self.assertEqual(event_quarters(ev_inner), Fraction(2, 15))
        spec = {
            "part_id": "P1",
            "part_name": "Piano",
            "n_staves": 1,
            "staves": [{"clef": "G2", "key_fifths": 0}],
            "measures": [
                {
                    "global_m": 1,
                    "time_sig": "1/4",
                    "voices": [
                        {
                            "voice": 1,
                            "default_staff": 1,
                            "events": [
                                {"kind": "note", "pitch": "C4", "type": "16th", "tuplets": [{"actual": 5, "normal": 4, "number": 1, "action": "start"}]},
                                {"kind": "note", "pitch": "D4", "type": "16th", "tuplets": [{"actual": 5, "normal": 4, "number": 1}]},
                                {"kind": "note", "pitch": "E4", "type": "16th", "tuplets": [{"actual": 5, "normal": 4, "number": 1}]},
                                {"kind": "note", "pitch": "F4", "type": "16th", "tuplets": [{"actual": 5, "normal": 4, "number": 1}, {"actual": 3, "normal": 2, "number": 2, "action": "start"}]},
                                {"kind": "note", "pitch": "G4", "type": "16th", "tuplets": [{"actual": 5, "normal": 4, "number": 1}, {"actual": 3, "normal": 2, "number": 2}]},
                                {"kind": "note", "pitch": "A4", "type": "16th", "tuplets": [{"actual": 5, "normal": 4, "number": 1, "action": "stop"}, {"actual": 3, "normal": 2, "number": 2, "action": "stop"}]},
                            ],
                        }
                    ],
                }
            ],
        }
        xml_str, report = build_musicxml(spec, normalize_playback_terms=False)
        self.assertEqual(report["dtd_order_violations"], 0)
        self.assertEqual(report["measures_beat_exact"], 1)
        root = ET.fromstring(xml_str)
        # Nested note has combined time-modification 15:8 and nested tuplet number="2" with tuplet-actual=3
        tms = [(tm.findtext("actual-notes"), tm.findtext("normal-notes")) for tm in root.findall(".//time-modification")]
        self.assertIn(("15", "8"), tms)
        self.assertIsNotNone(root.find(".//tuplet[@number='2'][@type='start']/tuplet-actual/tuplet-number"))

    def test_contemporary_extensions_strictly_gated_and_valid_when_on(self) -> None:
        base_spec = {
            "part_id": "P1",
            "part_name": "Contemporary Flute",
            "n_staves": 1,
            "staves": [{"clef": "G2", "key_fifths": 0}],
            "measures": [
                {
                    "global_m": 1,
                    "time_sig": "4/4",
                    "header_directions": [
                        {"type": "percussion", "perc_kind": "beater", "value": "yarn", "tip": "up"},
                        {"type": "scordatura", "accords": [{"string": 1, "step": "E", "alter": -0.5, "octave": 5}]},
                        {"type": "accordion_registration", "high": True, "middle": 2, "low": True},
                        {"type": "symbol", "smufl": "stringsOverpressureDownBow"},
                        {"type": "other_direction", "text": "jet whistle", "smufl": "windJetWhistle"},
                    ],
                    "voices": [
                        {
                            "voice": 1,
                            "default_staff": 1,
                            "events": [
                                {
                                    "kind": "note",
                                    "pitch": "C4",
                                    "alter": 0.25,
                                    "type": "eighth",
                                    "accidental": {"value": "sharp-up", "smufl": "accidentalSharpArrowUp"},
                                    "notehead": {"value": "other", "smufl": "noteheadXBlack"},
                                    "notehead_text": "kiss",
                                    "beam_fan": "accel",
                                    "glissando": {"type": "start", "line_type": "solid", "text": "gliss."},
                                    "ornaments": ["haydn", {"type": "other-ornament", "smufl": "ornamentHaydn", "text": "ord"}],
                                    "articulations": [
                                        {"type": "breath-mark", "value": "salzedo"},
                                        {"type": "other-articulation", "smufl": "articMarcatoAbove", "text": "snap"},
                                    ],
                                    "technical": [
                                        {"type": "hole", "hole_type": "C#", "hole_closed": "half", "location": "right"},
                                        {"type": "harmon-mute", "harmon_closed": "half"},
                                        {"type": "arrow", "arrow_direction": "up", "arrow_style": "single"},
                                        {"type": "handbell", "text": "damp"},
                                        {"type": "barre", "action": "start"},
                                        "fingernails",
                                        {"type": "other-technical", "smufl": "stringsHalfHarmonic", "text": "1/2"},
                                    ],
                                    "other_notation": {"type": "single", "smufl": "wiggleTrill", "text": "vib"},
                                },
                                {
                                    "kind": "note",
                                    "pitch": "D4",
                                    "type": "eighth",
                                    "glissando": {"type": "stop", "line_type": "solid"},
                                    "technical": [{"type": "barre", "action": "stop"}],
                                },
                                {"kind": "note", "pitch": "E4", "type": "half"},
                                {"kind": "note", "pitch": "F4", "type": "quarter"},
                            ],
                        }
                    ],
                }
            ],
        }

        # 1) When contemporary_extension=False (default): feathered beams, 29 extra microtones, SMuFL/contemporary tags MUST NOT leak!
        import copy
        xml_off, rep_off = build_musicxml(copy.deepcopy(base_spec), normalize_playback_terms=False)
        self.assertEqual(rep_off["dtd_order_violations"], 0)
        root_off = ET.fromstring(xml_off)
        self.assertEqual(len(root_off.findall(".//beam[@fan]")), 0)
        self.assertIsNone(root_off.find(".//accidental"))
        self.assertIsNone(root_off.find(".//notehead-text"))
        self.assertIsNone(root_off.find(".//other-notation"))
        self.assertIsNone(root_off.find(".//technical/hole"))
        self.assertIsNone(root_off.find(".//direction-type/percussion"))
        self.assertIsNone(root_off.find(".//direction-type/scordatura"))
        self.assertIsNone(root_off.find(".//direction-type/symbol"))

        # 2) When contemporary_extension=True: ALL contemporary MusicXML 4.0 elements emit with 0 DTD violations!
        spec_on = copy.deepcopy(base_spec)
        spec_on["contemporary_extension"] = True
        xml_on, rep_on = build_musicxml(spec_on, normalize_playback_terms=False)
        self.assertEqual(rep_on["dtd_order_violations"], 0)
        self.assertEqual(rep_on["measures_beat_exact"], 1)
        root_on = ET.fromstring(xml_on)
        self.assertIsNotNone(root_on.find(".//beam[@fan='accel']"))
        self.assertEqual(root_on.findtext(".//pitch/alter"), "0.25")
        acc_el = root_on.find(".//accidental")
        self.assertIsNotNone(acc_el)
        self.assertEqual(acc_el.text, "sharp-up")
        self.assertEqual(acc_el.get("smufl"), "accidentalSharpArrowUp")
        self.assertEqual(root_on.find(".//notehead").get("smufl"), "noteheadXBlack")
        self.assertEqual(root_on.findtext(".//notehead-text/display-text"), "kiss")
        self.assertEqual(root_on.find(".//glissando[@type='start']").get("line-type"), "solid")
        self.assertEqual(root_on.find(".//glissando[@type='start']").text, "gliss.")
        self.assertIsNotNone(root_on.find(".//ornaments/haydn"))
        self.assertIsNotNone(root_on.find(".//ornaments/other-ornament[@smufl='ornamentHaydn']"))
        self.assertEqual(root_on.findtext(".//articulations/breath-mark"), "salzedo")
        self.assertIsNotNone(root_on.find(".//articulations/other-articulation[@smufl='articMarcatoAbove']"))
        self.assertEqual(root_on.findtext(".//technical/hole/hole-closed"), "half")
        self.assertEqual(root_on.findtext(".//technical/harmon-mute/harmon-closed"), "half")
        self.assertEqual(root_on.findtext(".//technical/arrow/arrow-direction"), "up")
        self.assertEqual(root_on.findtext(".//technical/handbell"), "damp")
        self.assertIsNotNone(root_on.find(".//technical/barre[@type='start']"))
        self.assertIsNotNone(root_on.find(".//technical/fingernails"))
        self.assertIsNotNone(root_on.find(".//notations/other-notation[@smufl='wiggleTrill']"))
        self.assertEqual(root_on.findtext(".//direction-type/percussion/beater"), "yarn")
        self.assertEqual(root_on.findtext(".//direction-type/scordatura/accord/tuning-alter"), "-0.5")
        self.assertEqual(root_on.findtext(".//direction-type/accordion-registration/accordion-middle"), "2")
        self.assertEqual(root_on.findtext(".//direction-type/symbol"), "stringsOverpressureDownBow")
        self.assertEqual(root_on.find(".//direction-type/other-direction").get("smufl"), "windJetWhistle")

    def test_zero_prompt_pollution_when_contemporary_off(self) -> None:
        job_off = _make_dummy_job(contemporary_extension=False)
        job_on = _make_dummy_job(contemporary_extension=True)
        add_off = build_track_and_band_prompt_addenda(job_off)
        add_on = build_track_and_band_prompt_addenda(job_on)
        self.assertNotIn("CONTEMPORARY / EXTENDED NOTATION MODE", add_off)
        self.assertNotIn("beam_fan", add_off)
        self.assertIn(CONTEMPORARY_MUSICXML_PROMPT_ADDENDUM, add_on)

        # Full pipeline prompts: OFF must NOT mention --contemporary or Contemporary Mode; ON MUST!
        p_off = build_agent_full_pipeline_prompt(pdf_hint="score.pdf", enable_contemporary=False, profile="standard")
        p_on = build_agent_full_pipeline_prompt(pdf_hint="score.pdf", enable_contemporary=True, profile="standard")
        self.assertNotIn("--contemporary", p_off)
        self.assertIn("NEVER call `WebSearch`", p_off)
        self.assertIn("--contemporary", p_on)
        self.assertIn("AT MOST 1 web lookup per unfamiliar contemporary symbol", p_on)

        # WorkBuddy profile too
        wb_off = build_agent_full_pipeline_prompt(pdf_hint="score.pdf", enable_contemporary=False, profile="workbuddy")
        wb_on = build_agent_full_pipeline_prompt(pdf_hint="score.pdf", enable_contemporary=True, profile="workbuddy")
        self.assertNotIn("--contemporary", wb_off)
        self.assertIn("禁止联网搜谱", wb_off)
        self.assertIn("--contemporary", wb_on)
        self.assertIn("现代技法模式已开启", wb_on)

        # Handoff prompt without run_dir stays strictly classical
        ho_off = build_agent_handoff_prompt(None, profile="standard")
        self.assertIn("NEVER call `WebSearch`", ho_off)

    def test_ui_toggle_present_next_to_band_switch(self) -> None:
        html = (Path(__file__).resolve().parent.parent / "app" / "static" / "index.html").read_text(encoding="utf-8")
        idx_band = html.find('id="rosterBandExtCb"')
        idx_contemp = html.find('id="rosterContempExtCb"')
        self.assertGreater(idx_band, 0)
        self.assertGreater(idx_contemp, idx_band)
        # Placed right beside Band switch (within 600 chars) and styled with same sp-bu-band class
        self.assertLess(idx_contemp - idx_band, 600)
        self.assertIn('<label class="sp-bu-band" for="rosterContempExtCb">', html)

    def test_common_additive_compound_meters_senza_misura_barline_and_beat_repeat(self) -> None:
        from app.step4_omr.schema import parse_time_sig, parse_time_sig_spec

        # 1) Additive 4+4+3/16 and compound 2/4+3/8 work in COMMON base layer (contemporary_extension=False)
        self.assertEqual(parse_time_sig("4+4+3/16"), (11, 16, Fraction(11, 4)))
        self.assertEqual(parse_time_sig("2/4+3/8"), (7, 8, Fraction(7, 2)))
        sp_add = parse_time_sig_spec("4+4+3/16")
        self.assertEqual(sp_add["pairs"], [("4+4+3", 16)])
        self.assertEqual(sp_add["groups_q"], [Fraction(1, 1), Fraction(1, 1), Fraction(3, 4)])

        spec = {
            "part_id": "P1",
            "part_name": "Strings",
            "n_staves": 1,
            "staves": [{"clef": "G2", "key_fifths": 0}],
            "measures": [
                {
                    "global_m": 1,
                    "time_sig": "4+4+3/16",
                    "key_cancel": 2,
                    "header_directions": [{"type": "eyeglasses"}],
                    "voices": [
                        {
                            "voice": 1,
                            "default_staff": 1,
                            "events": [
                                {"kind": "note", "pitch": "C4", "type": "16th"} for _ in range(11)
                            ],
                        }
                    ],
                    "right_barline": {"bar_style": "light-light", "fermata": "angled"},
                },
                {
                    "global_m": 2,
                    "time_sig": "2/4+3/8",
                    "beat_repeat": {"type": "start", "slashes": 1},
                    "voices": [
                        {
                            "voice": 1,
                            "default_staff": 1,
                            "events": [
                                {"kind": "note", "pitch": "D4", "type": "half"},
                                {
                                    "kind": "note",
                                    "pitch": "E4",
                                    "type": "quarter",
                                    "tuplet": {"actual": 2, "normal": 1, "normal_type": "quarter", "normal_dots": 1, "action": "start"},
                                },
                                {
                                    "kind": "note",
                                    "pitch": "F4",
                                    "type": "quarter",
                                    "tuplet": {"actual": 2, "normal": 1, "normal_type": "quarter", "normal_dots": 1, "action": "stop"},
                                },
                            ],
                        }
                    ],
                },
                {
                    "global_m": 3,
                    "time_sig": "senza-misura",
                    "voices": [
                        {
                            "voice": 1,
                            "default_staff": 1,
                            "events": [
                                {"kind": "note", "pitch": "G4", "type": "quarter"},
                                {"kind": "note", "pitch": "A4", "type": "half"},
                            ],
                        }
                    ],
                    "right_barline": {"bar_style": "dashed"},
                },
            ],
        }
        # Note M2: half (2q) + two 2:1 dotted-quarter tuplets would be 2 + 1 = 3q; use exact 7/2q (3.5q) via quarter+eighth+dotted-quarter
        spec["measures"][1]["voices"][0]["events"] = [
            {"kind": "note", "pitch": "D4", "type": "half"},
            {
                "kind": "note",
                "pitch": "E4",
                "type": "quarter",
                "dots": 1,
                "tuplet": {"actual": 2, "normal": 1, "normal_type": "quarter", "normal_dots": 1, "action": "start"},
            },
            {
                "kind": "note",
                "pitch": "F4",
                "type": "quarter",
                "dots": 1,
                "tuplet": {"actual": 2, "normal": 1, "normal_type": "quarter", "normal_dots": 1, "action": "stop"},
            },
        ]
        xml_str, report = build_musicxml(spec, normalize_playback_terms=False)
        self.assertEqual(report["dtd_order_violations"], 0)
        self.assertEqual(report["measures_beat_exact"], 3)
        root = ET.fromstring(xml_str)
        # Additive 4+4+3/16 emitted verbatim AND beamed into 3 groups (4 + 4 + 3)
        m1 = root.findall(".//measure")[0]
        self.assertEqual(m1.findtext("./attributes/time/beats"), "4+4+3")
        self.assertEqual(m1.findtext("./attributes/time/beat-type"), "16")
        self.assertEqual(m1.findtext("./attributes/key/cancel"), "2")
        self.assertIsNotNone(m1.find(".//direction-type/eyeglasses"))
        self.assertEqual(m1.findtext("./barline[@location='right']/fermata"), "angled")
        m1_beam1 = [n.findtext("./beam[@number='1']") for n in m1.findall("./note")]
        # Group 1: idx 0..3 (begin,cont,cont,end); Group 2: idx 4..7; Group 3: idx 8..10
        self.assertEqual(m1_beam1, ["begin", "continue", "continue", "end", "begin", "continue", "continue", "end", "begin", "continue", "end"])
        # Compound 2/4+3/8 emits two <beats>/<beat-type> pairs + beat-repeat + normal-dot
        m2 = root.findall(".//measure")[1]
        self.assertEqual([e.text for e in m2.findall("./attributes/time/beats")], ["2", "3"])
        self.assertEqual([e.text for e in m2.findall("./attributes/time/beat-type")], ["4", "8"])
        self.assertIsNotNone(m2.find("./attributes/measure-style/beat-repeat[@type='start']"))
        self.assertIsNotNone(m2.find(".//time-modification/normal-dot"))
        # Senza misura emits <time><senza-misura/></time> and auto-stops beat-repeat
        m3 = root.findall(".//measure")[2]
        self.assertIsNotNone(m3.find("./attributes/time/senza-misura"))
        self.assertIsNotNone(m3.find("./attributes/measure-style/beat-repeat[@type='stop']"))

    def test_contemporary_custom_key_interchangeable_metronome_note_and_timed_seconds(self) -> None:
        spec = {
            "part_id": "P1",
            "part_name": "Contemporary Solo",
            "contemporary_extension": True,
            "n_staves": 1,
            "staves": [{"clef": "G2", "key_fifths": 0}],
            "custom_key": [
                {"step": "F", "alter": 0.5, "accidental": "quarter-sharp"},
                {"step": "B", "alter": -1.0, "accidental": "flat"},
            ],
            "measures": [
                {
                    "global_m": 1,
                    "time_sig": {"time_sig": "3/4", "interchangeable": "6/8", "symbol": "single-number"},
                    "header_directions": [
                        {
                            "type": "metronome",
                            "metronome_notes_left": [
                                {"type": "eighth", "beams": {1: "begin"}, "tuplet": {"type": "start", "actual": 3, "normal": 2}},
                                {"type": "eighth", "beams": {1: "end"}, "tuplet": {"type": "stop"}},
                            ],
                            "metronome_notes_right": [{"type": "quarter"}],
                        }
                    ],
                    "voices": [
                        {
                            "voice": 1,
                            "default_staff": 1,
                            "events": [
                                {"kind": "note", "pitch": "C4", "type": "half", "dots": 1},
                            ],
                        }
                    ],
                },
                {
                    "global_m": 2,
                    "duration_seconds": 8,
                    "voices": [
                        {
                            "voice": 1,
                            "default_staff": 1,
                            "events": [
                                {"kind": "note", "pitch": "D4", "type": "whole"},
                            ],
                        }
                    ],
                },
            ],
        }
        xml_str, report = build_musicxml(spec, normalize_playback_terms=False)
        self.assertEqual(report["dtd_order_violations"], 0)
        self.assertEqual(report["measures_beat_exact"], 2)
        root = ET.fromstring(xml_str)
        m1, m2 = root.findall(".//measure")
        self.assertEqual([e.text for e in m1.findall("./attributes/key/key-step")], ["F", "B"])
        self.assertEqual([e.text for e in m1.findall("./attributes/key/key-accidental")], ["quarter-sharp", "flat"])
        self.assertEqual(m1.find("./attributes/time").get("symbol"), "single-number")
        self.assertEqual(m1.findtext("./attributes/time/interchangeable/beats"), "6")
        self.assertEqual(len(m1.findall(".//metronome/metronome-note")), 3)
        self.assertEqual(m1.findtext(".//metronome/metronome-relation"), "equals")
        # Timed free bar: 4 quarters in 8 seconds -> printed ca. 8" + playback tempo = 30 BPM!
        self.assertEqual(m2.findtext(".//direction-type/words"), 'ca. 8"')
        self.assertEqual(m2.find(".//direction/sound").get("tempo"), "30")

    def test_band_chord_frame_and_all_remaining_w3c_musicxml4_elements(self) -> None:
        # 1) Band fret chord diagram prompt stays strictly in band_extension=True
        job_cl = _make_dummy_job(band_extension=False, contemporary_extension=False)
        job_bd = _make_dummy_job(band_extension=True, contemporary_extension=False)
        self.assertNotIn("frame_strings", build_track_and_band_prompt_addenda(job_cl))
        self.assertIn("frame_strings", build_track_and_band_prompt_addenda(job_bd))

        # 2) Compile Band chord <frame> + all remaining Common + Contemporary W3C MusicXML 4.0 elements with 0 DTD violations
        spec = {
            "part_id": "P1",
            "part_name": "Full W3C Test",
            "contemporary_extension": True,
            "n_staves": 2,
            "staves": [
                {
                    "clef": {"sign": "none", "size": "cue", "after_barline": True},
                    "staff_type": "ossia",
                    "staff_lines": 3,
                    "staff_size": 75,
                    "line_details": [{"line": 2, "line_type": "dashed"}],
                },
                {"clef": "F4", "key_fifths": 0},
            ],
            "staff_keys": {1: 0, 2: -3},
            "measures": [
                {
                    "global_m": 1,
                    "staff_times": {1: "4/4", 2: "4/4"},
                    "harmonies": [
                        {
                            "chord": "Em7",
                            "beat": 1,
                            "frame": {
                                "frame_strings": 6,
                                "frame_frets": 4,
                                "first_fret": 1,
                                "frame_notes": [
                                    {"string": 6, "fret": 0},
                                    {"string": 5, "fret": 2, "fingering": "2", "barre": "start"},
                                    {"string": 1, "fret": 2, "barre": "stop"},
                                ],
                            },
                        }
                    ],
                    "header_directions": [
                        {"type": "words", "text": "Boxed cue", "enclosure": "rectangle"},
                        {"type": "staff_divide", "divide_type": "up-down"},
                    ],
                    "voices": [
                        {
                            "voice": 1,
                            "default_staff": 1,
                            "events": [
                                {
                                    "kind": "note",
                                    "pitch": "C5",
                                    "type": "half",
                                    "ties": [{"type": "start", "line_type": "dashed"}],
                                    "slurs": [{"type": "start", "number": 1, "line_type": "dotted"}],
                                    "tremolo": {"type": "unmeasured", "smufl": "unmeasuredTremoloPenderecki"},
                                    "dynamics": ["sfz"],
                                    "fermata": {"type": "inverted", "shape": "angled"},
                                    "lyrics": [{"laughing": True, "end_line": True}],
                                    "play_ipa": "ʃ",
                                    "semi_pitched": "high",
                                    "barline_after": {"bar_style": "dashed"},
                                },
                                {
                                    "kind": "note",
                                    "pitch": "C5",
                                    "type": "half",
                                    "ties": [{"type": "stop", "line_type": "dashed"}],
                                    "slurs": [{"type": "stop", "number": 1}],
                                    "lyrics": [{"humming": True, "end_paragraph": True}],
                                },
                            ],
                        },
                        {
                            "voice": 5,
                            "default_staff": 2,
                            "events": [
                                {
                                    "kind": "note",
                                    "pitch": "G2",
                                    "type": "whole",
                                    "figured_bass": {"figures": [{"prefix": "sharp", "figure_number": "6", "suffix": "slash", "extend": "start"}]},
                                }
                            ],
                        },
                    ],
                },
                {
                    "global_m": 2,
                    "unmeasured": True,
                    "voices": [
                        {
                            "voice": 1,
                            "default_staff": 1,
                            "events": [
                                {"kind": "note", "pitch": "D5", "type": "512th"},
                                {"kind": "note", "pitch": "E5", "type": "512th"},
                                {"kind": "note", "pitch": "F5", "type": "long"},
                            ],
                        },
                        {
                            "voice": 5,
                            "default_staff": 2,
                            "events": [{"kind": "measure_rest", "staff": 2}],
                        },
                    ],
                },
            ],
        }
        xml_str, report = build_musicxml(spec, normalize_playback_terms=False)
        self.assertEqual(report["dtd_order_violations"], 0)
        root = ET.fromstring(xml_str)
        m1 = root.findall(".//measure")[0]
        # Polytonal <key number="1/2"> and polymetric <time number="1/2">
        self.assertEqual(m1.findtext("./attributes/key[@number='2']/fifths"), "-3")
        self.assertEqual(len(m1.findall("./attributes/time")), 2)
        # Clef none (no <line>) + cue/after-barline + Ossia staff-type + line-detail + staff-size
        c1 = m1.find("./attributes/clef[@number='1']")
        self.assertEqual(c1.findtext("sign"), "none")
        self.assertIsNone(c1.find("line"))
        self.assertEqual(c1.get("size"), "cue")
        self.assertEqual(c1.get("after-barline"), "yes")
        sd1 = m1.find("./attributes/staff-details[@number='1']")
        self.assertEqual(sd1.findtext("staff-type"), "ossia")
        self.assertEqual(sd1.find("./line-detail[@line='2']").get("line-type"), "dashed")
        self.assertEqual(sd1.findtext("staff-size"), "75.0")
        # Chord fret <frame>
        fr = m1.find(".//harmony/frame")
        self.assertIsNotNone(fr)
        self.assertEqual(fr.findtext("frame-strings"), "6")
        self.assertEqual(len(fr.findall("frame-note")), 3)
        # Boxed words + staff-divide + mid-bar dashed barline + figured-bass
        self.assertEqual(m1.find(".//direction-type/words").get("enclosure"), "rectangle")
        self.assertIsNotNone(m1.find(".//direction-type/staff-divide[@type='up-down']"))
        self.assertEqual(m1.findtext("./barline[@location='middle']/bar-style"), "dashed")
        self.assertEqual(m1.findtext("./figured-bass/figure/figure-number"), "6")
        # Dashed tie + dotted slur + Z-roll tremolo smufl + note dynamics + inverted fermata + laughing/humming + ipa/semi-pitched
        self.assertEqual(m1.find(".//notations/tied[@type='start']").get("line-type"), "dashed")
        self.assertEqual(m1.find(".//notations/slur[@type='start']").get("line-type"), "dotted")
        self.assertEqual(m1.find(".//ornaments/tremolo").get("smufl"), "unmeasuredTremoloPenderecki")
        self.assertIsNotNone(m1.find(".//notations/dynamics/sfz"))
        self.assertEqual(m1.find(".//notations/fermata").get("type"), "inverted")
        self.assertIsNotNone(m1.find(".//lyric/laughing"))
        self.assertIsNotNone(m1.find(".//lyric/humming"))
        self.assertEqual(m1.findtext(".//play/ipa"), "ʃ")
        self.assertEqual(m1.findtext(".//play/semi-pitched"), "high")
        # 512th & long note types emitted cleanly in M2
        m2_types = [n.findtext("type") for n in root.findall(".//measure")[1].findall("./note") if n.findtext("type")]
        self.assertIn("512th", m2_types)
        self.assertIn("long", m2_types)

    def test_arpeggiated_non_adjacent_piano_ties_preserved_and_rest_ties_rejected(self) -> None:
        spec = {
            "part_id": "P1",
            "part_name": "Piano",
            "n_staves": 1,
            "staves": [{"clef": "G2", "key_fifths": 0}],
            "measures": [
                {
                    "global_m": 1,
                    "time_sig": "4/4",
                    "voices": [
                        {
                            "voice": 1,
                            "default_staff": 1,
                            "events": [
                                # Arpeggio F#4 -> G#4 -> A4 -> [F#4, G#4, A4] chord (all 3 hold!)
                                {"kind": "note", "pitch": "F#4", "type": "eighth", "ties": ["start"]},
                                {"kind": "note", "pitch": "G#4", "type": "eighth", "ties": ["start"]},
                                {"kind": "note", "pitch": "A4", "type": "eighth", "ties": ["start"]},
                                {"kind": "note", "pitch": "F#4", "type": "eighth", "ties": ["stop"]},
                                {"kind": "note", "pitch": "G#4", "type": "eighth", "chord": True, "ties": ["stop"]},
                                {"kind": "note", "pitch": "A4", "type": "eighth", "chord": True, "ties": ["stop"]},
                                # Tie across rest MUST still be rejected
                                {"kind": "note", "pitch": "C5", "type": "eighth", "ties": ["start"]},
                                {"kind": "rest", "type": "eighth"},
                                {"kind": "note", "pitch": "C5", "type": "quarter", "ties": ["stop"]},
                            ],
                        }
                    ],
                }
            ],
        }
        xml_str, report = build_musicxml(spec, normalize_playback_terms=False)
        self.assertEqual(report["dtd_order_violations"], 0)
        root = ET.fromstring(xml_str)
        notes = root.findall(".//measure/note")
        # Notes 0,1,2 (F#4,G#4,A4) all keep tie start; chord notes 3,4,5 all keep tie stop
        for idx in (0, 1, 2):
            self.assertEqual([t.get("type") for t in notes[idx].findall("tie")], ["start"])
        for idx in (3, 4, 5):
            self.assertEqual([t.get("type") for t in notes[idx].findall("tie")], ["stop"])
        # Note 6 (C5 before rest) and Note 8 (C5 after rest) MUST have ties stripped
        self.assertEqual(notes[6].findall("tie"), [])
        self.assertEqual(notes[8].findall("tie"), [])

    def test_step5_synthesizer_propagates_contemporary_extension(self) -> None:
        from pathlib import Path
        src = Path(__file__).resolve().parents[1] / "app" / "step5_synth" / "synthesizer.py"
        txt = src.read_text(encoding="utf-8")
        self.assertIn("enable_contemporary_extension", txt)
        self.assertIn('"contemporary_extension": enable_contemporary_extension', txt)

    def test_trailing_after_grace_emitted_last_before_measure_end_and_multi_voice_migrates(self) -> None:
        spec = {
            "part_id": "P1",
            "part_name": "Piano",
            "n_staves": 3,
            "staves": [
                {"clef": "G2", "key_fifths": 4},
                {"clef": "F4", "key_fifths": 4},
                {"clef": "F4", "key_fifths": 4},
            ],
            "measures": [
                {
                    "global_m": 1,
                    "time_sig": "4/4",
                    "voices": [
                        {
                            "voice": 1,
                            "default_staff": 1,
                            "events": [
                                {"kind": "note", "staff": 1, "pitch": "C#5", "type": "whole"},
                                # Cross-staff trailing rapide grace run (like Ravel m.18 / m.37)
                                {"kind": "note", "staff": 2, "pitch": "B3", "type": "32nd", "grace": True},
                                {"kind": "note", "staff": 2, "pitch": "E4", "type": "32nd", "grace": True},
                                {"kind": "note", "staff": 1, "pitch": "A4", "type": "32nd", "grace": True},
                                {"kind": "note", "staff": 1, "pitch": "E5", "type": "32nd", "grace": True},
                            ],
                        },
                        {
                            "voice": 5,
                            "default_staff": 2,
                            "events": [
                                {"kind": "note", "staff": 2, "pitch": "C#3", "type": "whole"},
                            ],
                        },
                        # Staff 3 intentionally omitted -> compiler auto-fills measure_rest BEFORE trailing-grace voice!
                    ],
                },
                {
                    "global_m": 2,
                    "voices": [
                        {"voice": 1, "default_staff": 1, "events": [{"kind": "note", "staff": 1, "pitch": "G#5", "type": "whole"}]},
                        {"voice": 5, "default_staff": 2, "events": [{"kind": "note", "staff": 2, "pitch": "G#3", "type": "whole"}]},
                        {"voice": 9, "default_staff": 3, "events": [{"kind": "measure_rest", "staff": 3}]},
                    ],
                },
            ],
        }
        xml_str, report = build_musicxml(spec, normalize_playback_terms=False)
        self.assertEqual(report["dtd_order_violations"], 0)
        root = ET.fromstring(xml_str)
        m1 = root.findall(".//measure")[0]
        children = list(m1)
        last_grace_idx = max(i for i, el in enumerate(children) if el.tag == "note" and el.find("grace") is not None)
        # NO <backup> may follow the trailing grace sequence!
        after_tags = [el.tag for el in children[last_grace_idx + 1 :]]
        self.assertNotIn("backup", after_tags)
        self.assertNotIn("note", after_tags)
        # All 4 trailing grace notes carry steal-time-previous and 3 beam levels
        grace_notes = [el for el in children if el.tag == "note" and el.find("grace") is not None]
        self.assertEqual(len(grace_notes), 4)
        self.assertTrue(all(g.find("grace").get("steal-time-previous") == "25" for g in grace_notes))
        self.assertEqual([g.findtext("./beam[@number='1']") for g in grace_notes], ["begin", "continue", "continue", "end"])

    def test_cross_staff_partial_explicit_beams_still_autobeams_sextuplets_and_32nds(self) -> None:
        # Mirrors Ravel m.35/m.37: voice 1 has un-beamed 32nds + two 6:4 sextuplets on staff 1,
        # followed by a cross-staff explicitly beamed run at the end of the bar.
        evs = []
        # Beat 1: 8 regular 32nd notes (no explicit beams)
        for p in ("F#6", "D6", "B5", "F#5", "G#6", "D6", "B5", "G#5"):
            evs.append({"kind": "note", "staff": 1, "pitch": p, "type": "32nd"})
        # Beat 2: two 6:4 32nd sextuplets (12 notes, no explicit beams)
        for grp_p in (
            ("E#6", "C##6", "A#5", "E#5", "C##5", "A#4"),
            ("E#5", "C##5", "A#4", "E#4", "A#4", "C##5"),
        ):
            for idx, p in enumerate(grp_p):
                act = "start" if idx == 0 else ("stop" if idx == 5 else None)
                evs.append({
                    "kind": "note", "staff": 1, "pitch": p, "type": "32nd",
                    "tuplet": {"actual": 6, "normal": 4, "action": act},
                })
        # Beat 3: 8 regular 32nd notes (no explicit beams)
        for p in ("F#5", "D5", "B4", "F#4", "G#5", "D5", "B4", "G#4"):
            evs.append({"kind": "note", "staff": 1, "pitch": p, "type": "32nd"})
        # Beat 4: 8 cross-staff 32nd notes WITH explicit VLM beams (staff 1 -> staff 2)
        cs_notes = [
            (1, "E#5"), (1, "C##5"), (1, "A#4"), (1, "E#4"),
            (1, "C##4"), (1, "A#3"), (2, "E#3"), (2, "A#2"),
        ]
        for idx, (st, p) in enumerate(cs_notes):
            bval = "begin" if idx == 0 else ("end" if idx == len(cs_notes) - 1 else "continue")
            evs.append({
                "kind": "note", "staff": st, "pitch": p, "type": "32nd",
                "beams": {"1": bval, "2": bval, "3": bval},
            })

        spec = {
            "part_id": "P1",
            "part_name": "Piano",
            "n_staves": 2,
            "staves": [{"clef": "G2", "key_fifths": 4}, {"clef": "F4", "key_fifths": 4}],
            "measures": [
                {
                    "global_m": 35,
                    "time_sig": "4/4",
                    "voices": [
                        {"voice": 1, "default_staff": 1, "events": evs},
                        {"voice": 5, "default_staff": 2, "events": [{"kind": "measure_rest", "staff": 2}]},
                    ],
                }
            ],
        }
        xml_str, report = build_musicxml(spec, normalize_playback_terms=False)
        self.assertEqual(report["dtd_order_violations"], 0)
        self.assertEqual(report["measures_beat_exact"], 1)
        root = ET.fromstring(xml_str)
        v1_notes = [n for n in root.findall(".//measure/note") if n.findtext("voice") == "1"]
        self.assertEqual(len(v1_notes), 36)
        # EVERY SINGLE ONE of the 36 32nd notes (including all 12 sextuplet notes!) must have 3 beam levels!
        for idx, n in enumerate(v1_notes):
            beams = [b.text for b in n.findall("beam")]
            self.assertEqual(len(beams), 3, f"Note {idx} missing 32nd beams: {beams}")
        # Both 6:4 sextuplets (indices 8..13 and 14..19) must each form a clean 6-note beam group
        self.assertEqual([n.findtext("./beam[@number='1']") for n in v1_notes[8:14]], ["begin", "continue", "continue", "continue", "continue", "end"])
        self.assertEqual([n.findtext("./beam[@number='1']") for n in v1_notes[14:20]], ["begin", "continue", "continue", "continue", "continue", "end"])
        # Explicit cross-staff group (28..35) stays intact as one 8-note group
        self.assertEqual([n.findtext("./beam[@number='1']") for n in v1_notes[28:36]], ["begin"] + ["continue"] * 6 + ["end"])


if __name__ == "__main__":
    unittest.main()
