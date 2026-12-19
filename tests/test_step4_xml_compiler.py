"""Unit tests for Step 4 MusicXML 4.0 compiler (chords, multi-voice, grand-2/3, 1-line percussion, tuplets, unmeasured)."""

from __future__ import annotations

import xml.etree.ElementTree as ET

from app.step4_omr.xml_compiler import build_multipart_musicxml, build_musicxml


def test_grand2_chords_multivoice_cross_staff() -> None:
    spec = {
        "metadata": {"title": "Grand Test", "part_name": "Piano", "midi_program": 1},
        "n_staves": 2,
        "staves": [{"clef": "G2", "key_fifths": 4}, {"clef": "F4", "key_fifths": 4}],
        "measures": [
            {
                "global_m": 1,
                "time_sig": "4/4",
                "voices": [
                    {
                        "voice": 1,
                        "default_staff": 1,
                        "events": [
                            {
                                "kind": "note", "pitch": "E5", "type": "half", "staff": 1,
                                "directions_before": [{"type": "dynamics", "val": "p", "placement": "below"}],
                            },
                            {"kind": "note", "pitch": "G#4", "type": "half", "chord": True, "staff": 1},
                            {"kind": "note", "pitch": "B4", "type": "quarter", "staff": 1},
                            {"kind": "note", "pitch": "C#4", "type": "quarter", "staff": 2},
                        ],
                    },
                    {
                        "voice": 5,
                        "default_staff": 2,
                        "events": [
                            {"kind": "note", "pitch": "E2", "type": "whole", "staff": 2},
                        ],
                    },
                ],
            }
        ],
    }
    xml_out, rep = build_musicxml(spec)
    assert rep["status"] == "OK", rep
    assert rep["measures_beat_exact"] == 1
    root = ET.fromstring(xml_out)
    assert root.findtext(".//attributes/staves") == "2"
    assert len(root.findall(".//backup")) == 1
    assert len(root.findall(".//chord")) == 1
    staves_used = [el.text for el in root.findall(".//note/staff")]
    assert "1" in staves_used and "2" in staves_used


def test_1line_unpitched_percussion_and_tuplets() -> None:
    spec = {
        "metadata": {"title": "Perc Test", "part_name": "Snare Drum"},
        "n_staves": 1,
        "is_unpitched": True,
        "staff_lines": 1,
        "staves": [{"clef": "perc", "key_fifths": 0}],
        "measures": [
            {
                "global_m": 1,
                "time_sig": "2/4",
                "voices": [
                    {
                        "voice": 1,
                        "default_staff": 1,
                        "events": [
                            {"kind": "note", "type": "eighth", "tuplet": {"actual": 3, "normal": 2, "action": "start"}},
                            {"kind": "note", "type": "eighth", "tuplet": {"actual": 3, "normal": 2}},
                            {"kind": "note", "type": "eighth", "tuplet": {"actual": 3, "normal": 2, "action": "stop"}},
                            {"kind": "rest", "type": "quarter"},
                        ],
                    }
                ],
            }
        ],
    }
    xml_out, rep = build_musicxml(spec)
    assert rep["status"] == "OK", rep
    root = ET.fromstring(xml_out)
    assert root.findtext(".//staff-details/staff-lines") == "1"
    assert len(root.findall(".//unpitched")) == 3
    assert len(root.findall(".//time-modification")) == 3


def test_unmeasured_cadenza_and_paired_notations() -> None:
    spec = {
        "metadata": {"title": "Cadenza", "part_name": "Violin"},
        "n_staves": 1,
        "staves": [{"clef": "G2", "key_fifths": 0}],
        "measures": [
            {
                "global_m": 1,
                "unmeasured": True,
                "right_barline": "none",
                "voices": [
                    {
                        "voice": 1,
                        "default_staff": 1,
                        "events": [
                            {
                                "kind": "note", "pitch": "A4", "type": "16th",
                                "slurs": [{"type": "start", "number": 1}],
                                "directions_before": [{"type": "wedge", "wedge_type": "crescendo", "number": 1}],
                            },
                            {"kind": "note", "pitch": "C5", "type": "16th"},
                            {
                                "kind": "note", "pitch": "E5", "type": "eighth",
                                "slurs": [{"type": "stop", "number": 1}],
                                "directions_after": [{"type": "wedge", "wedge_type": "stop", "number": 1}],
                            },
                        ],
                    }
                ],
            }
        ],
    }
    xml_out, rep = build_musicxml(spec)
    assert rep["status"] == "OK", rep
    assert rep["slurs_start_stop"] == [1, 1]
    assert rep["wedges_start_stop"] == [1, 1]
    root = ET.fromstring(xml_out)
    assert root.find(".//time").get("print-object") == "no"


def test_duplicate_voice_ids_across_staves_auto_remapped() -> None:
    spec = {
        "n_staves": 3,
        "staves": [{"clef": "G2"}, {"clef": "F4"}, {"clef": "F4"}],
        "measures": [
            {
                "global_m": 1,
                "time_sig": "3/4",
                "voices": [
                    {"voice": 1, "default_staff": 1, "events": [{"kind": "note", "pitch": "C5", "type": "half", "dots": 1}]},
                    {"voice": 1, "default_staff": 2, "events": [{"kind": "note", "pitch": "C3", "type": "half", "dots": 1}]},
                    {"voice": 1, "default_staff": 3, "events": [{"kind": "note", "pitch": "C2", "type": "half", "dots": 1}]},
                ],
            }
        ],
    }
    xml_out, rep = build_musicxml(spec)
    assert rep["status"] == "OK", rep
    root = ET.fromstring(xml_out)
    vids = {el.text for el in root.findall(".//note/voice")}
    assert len(vids) == 3, vids


def test_repeat_barlines_and_tie_beam_sanitizers() -> None:
    spec = {
        "metadata": {"title": "Paganini Sanitizer Test", "part_name": "Violin"},
        "n_staves": 1,
        "staves": [{"clef": "G2", "key_fifths": 0}],
        "measures": [
            {
                "global_m": 1,
                "time_sig": "2/4",
                "right_barline": {"bar_style": "light-heavy", "repeat": "backward"},
                "voices": [
                    {
                        "voice": 1,
                        "default_staff": 1,
                        "events": [
                            # Bogus tie across rest + bogus beam across rest
                            {"kind": "note", "pitch": "A4", "type": "eighth", "ties": ["start"], "beams": {"1": "begin"}},
                            {"kind": "rest", "type": "16th"},
                            {"kind": "note", "pitch": "A4", "type": "16th", "beams": {"1": "end"}},
                            # Four 16ths missing beam level 2 -> sanitizer must synthesize beam 2!
                            {"kind": "note", "pitch": "A4", "type": "16th", "beams": {"1": "begin"}},
                            {"kind": "note", "pitch": "C5", "type": "16th", "beams": {"1": "continue"}},
                            {"kind": "note", "pitch": "B4", "type": "16th", "beams": {"1": "continue"}},
                            {"kind": "note", "pitch": "A4", "type": "16th", "beams": {"1": "end"}},
                        ],
                    }
                ],
            },
            {
                "global_m": 2,
                "time_sig": "2/4",
                "left_barline": {"bar_style": "heavy-light", "repeat": "forward", "ending": {"number": "1", "type": "start"}},
                "voices": [
                    {
                        "voice": 1,
                        "default_staff": 1,
                        "events": [
                            {"kind": "note", "pitch": "E5", "type": "half", "ties": ["stop"]},
                        ],
                    }
                ],
            },
        ],
    }
    xml_out, rep = build_musicxml(spec)
    assert rep["status"] == "OK", rep
    root = ET.fromstring(xml_out)
    # Phantom ties stripped completely
    assert len(root.findall(".//tie")) == 0
    assert len(root.findall(".//tied")) == 0
    # Repeat barlines & ending emitted
    reps = [el.get("direction") for el in root.findall(".//barline/repeat")]
    assert reps == ["backward", "forward"], reps
    assert root.find(".//barline[@location='left']/ending") is not None
    # First 2 notes (separated by rest) have NO beam; 4 16th notes all have beam 1 AND beam 2
    m1_notes = root.findall(".//measure[@number='1']/note")
    assert len(m1_notes[0].findall("beam")) == 0
    assert len(m1_notes[2].findall("beam")) == 0
    for idx in (3, 4, 5, 6):
        bnums = [b.get("number") for b in m1_notes[idx].findall("beam")]
        assert bnums == ["1", "2"], (idx, bnums)


def test_metric_beaming_2_4_and_tuplet_split_and_slur_placement() -> None:
    # 8 consecutive 16th notes in 2/4 MUST split into 4 + 4 by beat, NOT 8 glued together!
    # Also slur placement on single-voice staff MUST be omitted (let MuseScore place on notehead side!)
    # And header_directions 'VAR 2' with placement='below' MUST be forced to 'above'!
    spec = {
        "metadata": {"title": "Metric Beaming Test", "part_name": "Violin"},
        "n_staves": 1,
        "staves": [{"clef": "G2", "key_fifths": 0}],
        "measures": [
            {
                "global_m": 25,
                "time_sig": "2/4",
                "header_directions": [{"type": "words", "text": "VAR 2", "placement": "below"}],
                "voices": [
                    {
                        "voice": 1,
                        "default_staff": 1,
                        "events": [
                            {"kind": "note", "pitch": "A4", "type": "16th", "stem": "up", "slurs": [{"type": "start", "number": 1, "placement": "below"}]},
                            {"kind": "note", "pitch": "G#4", "type": "16th", "stem": "down"},
                            {"kind": "note", "pitch": "A4", "type": "16th", "stem": "down"},
                            {"kind": "note", "pitch": "G#4", "type": "16th", "stem": "down"},
                            {"kind": "note", "pitch": "Bb4", "type": "16th", "grace": True, "grace_slash": True},
                            {"kind": "note", "pitch": "A4", "type": "16th", "stem": "down"},
                            {"kind": "note", "pitch": "B4", "type": "16th", "stem": "down"},
                            {"kind": "note", "pitch": "C5", "type": "16th", "stem": "down"},
                            {"kind": "note", "pitch": "D5", "type": "16th", "stem": "down", "slurs": [{"type": "stop", "number": 1}]},
                        ],
                    }
                ],
            },
            {
                "global_m": 13,
                "time_sig": "2/4",
                "voices": [
                    {
                        "voice": 1,
                        "default_staff": 1,
                        "events": [
                            {"kind": "note", "pitch": "E6", "type": "eighth", "tuplet": {"actual": 3, "normal": 2, "action": "start"}},
                            {"kind": "note", "pitch": "C6", "type": "eighth", "tuplet": {"actual": 3, "normal": 2}},
                            {"kind": "note", "pitch": "A5", "type": "eighth", "tuplet": {"actual": 3, "normal": 2, "action": "stop"}},
                            {"kind": "note", "pitch": "E5", "type": "eighth", "tuplet": {"actual": 3, "normal": 2, "action": "start"}},
                            {"kind": "note", "pitch": "C5", "type": "eighth", "tuplet": {"actual": 3, "normal": 2}},
                            {"kind": "note", "pitch": "A4", "type": "eighth", "tuplet": {"actual": 3, "normal": 2, "action": "stop"}},
                        ],
                    }
                ],
            },
        ],
    }
    xml_out, rep = build_musicxml(spec)
    assert rep["status"] == "OK", rep
    root = ET.fromstring(xml_out)
    # Header direction forced above
    assert root.find(".//measure[@number='25']/direction").get("placement") == "above"
    # Single-voice slur omits hardcoded placement
    sl_start = root.find(".//slur[@type='start']")
    assert sl_start is not None and sl_start.get("placement") is None
    # M25 beam 1 pattern across non-grace notes: begin, cont, cont, end | begin, cont, cont, end
    m25_non_grace = [n for n in root.findall(".//measure[@number='25']/note") if n.find("grace") is None]
    b1 = [n.findtext("beam[@number='1']") for n in m25_non_grace]
    assert b1 == ["begin", "continue", "continue", "end", "begin", "continue", "continue", "end"], b1
    # M25 first beat stems unified!
    stems_b1 = {n.findtext("stem") for n in m25_non_grace[:4]}
    assert len(stems_b1) == 1, stems_b1
    # M13 triplets split into 3 + 3
    m13_b1 = [n.findtext("beam[@number='1']") for n in root.findall(".//measure[@number='13']/note")]
    assert m13_b1 == ["begin", "continue", "end", "begin", "continue", "end"], m13_b1


def test_continuous_spanners_8va_dashes_wedge_and_pedal_glyph() -> None:
    spec = {
        "metadata": {"title": "Spanner Stitch Test", "part_name": "Piano"},
        "n_staves": 2,
        "staves": [{"clef": "G2", "key_fifths": 4}, {"clef": "G2", "key_fifths": 4}],
        "measures": [
            {
                "global_m": 1,
                "time_sig": "2/4",
                "voices": [
                    {
                        "voice": 1,
                        "default_staff": 1,
                        "events": [
                            {
                                "kind": "note", "pitch": "G#4", "type": "quarter",
                                "directions_before": [
                                    {"octave_shift": {"type": "down", "size": 8}, "placement": "above"},
                                    {"type": "dashes", "dash_type": "start", "text": "dim.", "number": 1, "placement": "below"},
                                ],
                            },
                            {
                                "kind": "note", "pitch": "B4", "type": "quarter",
                                "directions_after": [
                                    {"octave_shift": {"type": "stop", "size": 8}},
                                    {"type": "dashes", "dash_type": "stop", "number": 1},
                                ],
                            },
                        ],
                    },
                    {
                        "voice": 5,
                        "default_staff": 2,
                        "events": [
                            {
                                "kind": "note", "pitch": "E4", "type": "half",
                                "directions_before": [{"words": "2 Ped.", "placement": "below"}],
                            }
                        ],
                    },
                ],
            },
            {
                "global_m": 2,
                "time_sig": "2/4",
                "header_directions": [
                    {"staff": 1, "octave_shift": {"type": "down", "size": 8}},
                    {"staff": 1, "type": "dashes", "dash_type": "start", "text": "dim.", "number": 1},
                ],
                "voices": [
                    {
                        "voice": 1,
                        "default_staff": 1,
                        "events": [
                            {
                                "kind": "note", "pitch": "C#5", "type": "quarter",
                                "directions_after": [
                                    {"octave_shift": {"type": "stop", "size": 8}},
                                    {"type": "dashes", "dash_type": "stop", "number": 1},
                                ],
                            },
                            {"kind": "note", "pitch": "D#5", "type": "quarter"},
                        ],
                    },
                    {
                        "voice": 5,
                        "default_staff": 2,
                        "events": [{"kind": "note", "pitch": "E4", "type": "half"}],
                    },
                ],
            },
        ],
    }
    xml_out, rep = build_musicxml(spec)
    assert rep["status"] == "OK", rep
    root = ET.fromstring(xml_out)
    # 8va merged into 1 start + 1 stop across M1->M2, and pitches shifted +1 octave inside 8va!
    assert len(root.findall(".//octave-shift[@type='down']")) == 1
    assert len(root.findall(".//octave-shift[@type='stop']")) == 1
    st1_octs = [int(n.findtext("pitch/octave")) for n in root.findall(".//note") if n.findtext("staff") == "1"]
    assert st1_octs == [5, 5, 6, 5], st1_octs  # G#4->5, B4->5, C#5->6, D#5(after stop)->5
    # dim.---- dashes merged into 1 start + 1 stop across M1->M2!
    assert len(root.findall(".//dashes[@type='start']")) == 1
    assert len(root.findall(".//dashes[@type='stop']")) == 1
    # 2 Ped. converted to genuine <pedal sign='yes' line='no'/>
    ped = root.find(".//pedal")
    assert ped is not None and ped.get("sign") == "yes" and ped.get("line") == "no"


def test_midbar_spanner_stop_restart_and_unpitched_accidental_strip() -> None:
    # 1. Mid-bar 8va stop followed by a fresh 8va start in the same measure, plus duplicate start on final measure
    spec = {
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
                            {"kind": "note", "pitch": "C5", "type": "quarter", "directions_before": [{"octave_shift": {"type": "down", "size": 8}}], "directions_after": [{"octave_shift": {"type": "stop", "size": 8}}]},
                            {"kind": "note", "pitch": "D5", "type": "quarter"},
                            {"kind": "note", "pitch": "E5", "type": "half", "directions_before": [{"octave_shift": {"type": "down", "size": 8}}]},
                        ],
                    }
                ],
            },
            {
                "global_m": 2,
                "time_sig": "4/4",
                "header_directions": [{"octave_shift": {"type": "down", "size": 8}}],  # redundant start on final bar!
                "voices": [
                    {
                        "voice": 1,
                        "default_staff": 1,
                        "events": [
                            {"kind": "note", "pitch": "F5", "type": "whole", "directions_after": [{"octave_shift": {"type": "stop", "size": 8}}]},
                        ],
                    }
                ],
            },
        ],
    }
    xml_out, rep = build_musicxml(spec)
    assert rep["status"] == "OK", rep
    root = ET.fromstring(xml_out)
    # Exactly 2 starts (M1 beat 1 and M1 beat 3; M2 duplicate header start removed) and 2 stops
    assert len(root.findall(".//octave-shift[@type='down']")) == 2
    assert len(root.findall(".//octave-shift[@type='stop']")) == 2
    octs = [int(n.findtext("pitch/octave")) for n in root.findall(".//note")]
    assert octs == [6, 5, 6, 6], octs

    # 2. Unpitched 1-line percussion must strip accidental even if present in spec
    p_spec = {
        "n_staves": 1,
        "is_unpitched": True,
        "staff_lines": 1,
        "staves": [{"clef": "perc", "key_fifths": 0}],
        "measures": [
            {
                "global_m": 1,
                "time_sig": "5/4",
                "voices": [
                    {
                        "voice": 1,
                        "default_staff": 1,
                        "events": [
                            {"kind": "note", "type": "eighth", "accidental": "sharp"},
                            {"kind": "note", "type": "eighth"},
                            {"kind": "rest", "type": "whole"},
                        ],
                    }
                ],
            }
        ],
    }
    p_xml, p_rep = build_musicxml(p_spec)
    assert p_rep["status"] == "OK", p_rep
    p_root = ET.fromstring(p_xml)
    assert len(p_root.findall(".//accidental")) == 0
    assert len(p_root.findall(".//unpitched")) == 2
    b1 = [n.findtext("beam[@number='1']") for n in p_root.findall(".//note") if n.find("rest") is None]
    assert b1 == ["begin", "end"], b1

    # 3. Dynamics with 'value' alias + trailing bar-end cross-staff beamed after-grace
    d_spec = {
        "n_staves": 2,
        "staves": [{"clef": "G2", "key_fifths": 0}, {"clef": "F4", "key_fifths": 0}],
        "measures": [
            {
                "global_m": 1,
                "time_sig": "2/4",
                "voices": [
                    {
                        "voice": 1,
                        "default_staff": 1,
                        "events": [
                            {"kind": "note", "pitch": "E5", "type": "half", "directions_before": [{"type": "dynamics", "value": "ff"}]},
                        ],
                    },
                    {
                        "voice": 5,
                        "default_staff": 2,
                        "events": [
                            {"kind": "note", "pitch": "E3", "type": "half", "directions_before": [{"type": "dynamics", "value": "pp"}]},
                            {"kind": "note", "pitch": "B3", "type": "32nd", "grace": True, "staff": 2},
                            {"kind": "note", "pitch": "E4", "type": "32nd", "grace": True, "staff": 2},
                            {"kind": "note", "pitch": "A4", "type": "32nd", "grace": True, "staff": 1},
                        ],
                    },
                ],
            }
        ],
    }
    d_xml, d_rep = build_musicxml(d_spec)
    assert d_rep["status"] == "OK", d_rep
    d_root = ET.fromstring(d_xml)
    assert d_root.find(".//dynamics/ff") is not None
    assert d_root.find(".//dynamics/pp") is not None
    g_notes = [n for n in d_root.findall(".//note") if n.find("grace") is not None]
    assert len(g_notes) == 3
    assert all(n.find("grace").get("steal-time-previous") == "25" for n in g_notes)
    assert [n.findtext("beam[@number='1']") for n in g_notes] == ["begin", "continue", "end"]
    assert [n.findtext("beam[@number='3']") for n in g_notes] == ["begin", "continue", "end"]

    # 4. Auto-split confirmed 2x missed-barline bar (6 quarters in 3/4 -> two exact 3/4 bars)
    s2x_spec = {
        "n_staves": 2,
        "staves": [{"clef": "G2"}, {"clef": "F4"}],
        "measures": [
            {
                "global_m": 1,
                "time_sig": "3/4",
                "voices": [
                    {
                        "voice": 1,
                        "default_staff": 1,
                        "events": [
                            {"kind": "note", "pitch": "F4", "type": "half", "dots": 1, "slurs": [{"type": "start", "number": 1}]},
                            {"kind": "note", "pitch": "A4", "type": "half", "dots": 1, "slurs": [{"type": "stop", "number": 1}]},
                        ],
                    },
                    {
                        "voice": 5,
                        "default_staff": 2,
                        "events": [
                            {"kind": "note", "pitch": "D3", "type": "half", "dots": 1},
                            {"kind": "note", "pitch": "F3", "type": "half", "dots": 1},
                        ],
                    },
                ],
            }
        ],
    }
    s2x_xml, s2x_rep = build_musicxml(s2x_spec)
    assert s2x_rep["status"] == "OK" and s2x_rep["measures_total"] == 2 and s2x_rep["measures_beat_exact"] == 2, s2x_rep
    assert s2x_rep["slurs_start_stop"] == [1, 1]


def test_multipart_full_score_brackets_transpose_and_alignment() -> None:
    part_specs = [
        {
            "part_id": "P01",
            "part_name": "Flute 1",
            "metadata": {"part_name": "Flute 1", "midi_program": 74},
            "n_staves": 1,
            "staves": [{"clef": "G2", "key_fifths": 2}],
            "measures": [
                {"global_m": 1, "time_sig": "4/4", "voices": [{"voice": 1, "default_staff": 1, "events": [{"kind": "note", "pitch": "B5", "type": "whole"}]}]},
                {"global_m": 2, "time_sig": "4/4", "voices": [{"voice": 1, "default_staff": 1, "events": [{"kind": "measure_rest", "staff": 1}]}]},
            ],
        },
        {
            "part_id": "P04",
            "part_name": "Clarinet 1 & Clarinet 2",
            "metadata": {"part_name": "Clarinet 1 & Clarinet 2", "midi_program": 72},
            "n_staves": 1,
            "staves": [{"clef": "G2", "key_fifths": -1}],
            "transpose": {"diatonic": -2, "chromatic": -3, "octave_change": 0},
            "measures": [
                {"global_m": 1, "time_sig": "4/4", "voices": [{"voice": 1, "default_staff": 1, "events": [{"kind": "note", "pitch": "D5", "type": "whole"}]}]},
            ],  # intentionally 1 bar short -> must auto-pad bar 2
        },
        {
            "part_id": "P13",
            "part_name": "Violins I",
            "metadata": {"part_name": "Violins I", "midi_program": 41},
            "n_staves": 2,
            "staves": [{"clef": "G2", "key_fifths": 2}, {"clef": "G2", "key_fifths": 2}],
            "measures": [
                {
                    "global_m": 1,
                    "time_sig": "4/4",
                    "voices": [
                        {"voice": 1, "default_staff": 1, "events": [{"kind": "measure_rest", "staff": 1}]},
                        {"voice": 5, "default_staff": 2, "events": [{"kind": "note", "pitch": "F#4", "type": "whole", "staff": 2}]},
                    ],
                },
                {
                    "global_m": 2,
                    "time_sig": "4/4",
                    "voices": [
                        {"voice": 1, "default_staff": 1, "events": [{"kind": "measure_rest", "staff": 1}]},
                        {"voice": 5, "default_staff": 2, "events": [{"kind": "note", "pitch": "G4", "type": "whole", "staff": 2}]},
                    ],
                },
            ],
        },
    ]
    xml_out, rep = build_multipart_musicxml({"title": "Elgar Test", "composer": "E. Elgar"}, part_specs)
    assert rep["status"] == "OK", rep
    assert rep["parts_total"] == 3 and rep["measures_per_part"] == 2 and rep["measures_beat_exact"] == 6
    root = ET.fromstring(xml_out)
    # Woodwind group bracket wraps P01 + P04
    assert len(root.findall(".//part-list/part-group[@type='start']")) == 1
    assert len(root.findall(".//part-list/part-group[@type='stop']")) == 1
    # Clarinet transpose present
    tr = root.find(".//part[@id='P04']//transpose")
    assert tr is not None and tr.findtext("chromatic") == "-3" and tr.findtext("diatonic") == "-2"
    # All 3 parts have exactly 2 measures
    for pid in ("P01", "P04", "P13"):
        assert len(root.findall(f".//part[@id='{pid}']/measure")) == 2


def test_multilingual_lyrics_syllabic_elision_melisma_and_bilingual() -> None:
    spec = {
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
                            # Bilingual French (with redundant trailing hyphen auto-stripped) + Chinese with melisma start
                            {
                                "kind": "note",
                                "pitch": "E5",
                                "type": "eighth",
                                "lyrics": [
                                    {"number": 1, "syllabic": "begin", "text": "châ-"},
                                    {"number": 2, "syllabic": "single", "text": "梦", "extend": "start"},
                                ],
                            },
                            # French end + Chinese melisma stop (no text) + standalone vocal flag (NOT auto-beamed!)
                            {
                                "kind": "note",
                                "pitch": "F5",
                                "type": "eighth",
                                "lyrics": [
                                    {"number": 1, "syllabic": "end", "text": "-teau"},
                                    {"number": 2, "extend": "stop"},
                                ],
                            },
                            # Italian elision (two syllables on one note) + Russian Cyrillic
                            {
                                "kind": "note",
                                "pitch": "G5",
                                "type": "quarter",
                                "lyrics": [
                                    {"number": 1, "parts": [{"syllabic": "single", "text": "ch'io"}, {"syllabic": "begin", "text": "a-"}]},
                                    {"number": 2, "syllabic": "begin", "text": "Лю-"},
                                ],
                            },
                            # Japanese small-kana mora + Korean Hangul + German umlaut/eszett
                            {
                                "kind": "note",
                                "pitch": "A5",
                                "type": "quarter",
                                "lyrics": [
                                    {"number": 1, "syllabic": "single", "text": "しゃー"},
                                    {"number": 2, "syllabic": "single", "text": "사랑"},
                                    {"number": 3, "syllabic": "single", "text": "schöneß"},
                                ],
                            },
                            # Rest with accidental lyrics -> must be stripped cleanly!
                            {
                                "kind": "rest",
                                "type": "quarter",
                                "lyrics": [{"number": 1, "text": "oops"}],
                            },
                        ],
                    }
                ],
            }
        ],
    }
    xml_out, rep = build_musicxml(spec)
    assert rep["status"] == "OK", rep
    root = ET.fromstring(xml_out)
    notes = root.findall(".//note")
    # 1. Redundant hyphens stripped, UTF-8 preserved
    assert notes[0].findtext("lyric[@number='1']/syllabic") == "begin"
    assert notes[0].findtext("lyric[@number='1']/text") == "châ"
    assert notes[1].findtext("lyric[@number='1']/syllabic") == "end"
    assert notes[1].findtext("lyric[@number='1']/text") == "teau"
    # 2. Melisma extend start -> stop paired cleanly
    assert notes[0].find("lyric[@number='2']/extend").get("type") == "start"
    assert notes[1].find("lyric[@number='2']/extend").get("type") == "stop"
    assert notes[1].find("lyric[@number='2']/text") is None
    # 3. Vocal standalone flags preserved (no auto metric beam added!)
    assert notes[0].find("beam") is None and notes[1].find("beam") is None
    # 4. Italian elision + Cyrillic + Japanese + Korean + German intact
    el_lyr = notes[2].find("lyric[@number='1']")
    assert [t.text for t in el_lyr.findall("text")] == ["ch'io", "a"]
    assert el_lyr.findtext("elision") == "‿"
    # Dangling Cyrillic 'begin' with no following 'end' auto-closed to 'single' so MuseScore won't draw endless hyphens
    assert notes[2].findtext("lyric[@number='2']/text") == "Лю"
    assert notes[2].findtext("lyric[@number='2']/syllabic") == "single"
    assert notes[3].findtext("lyric[@number='1']/text") == "しゃー"
    assert notes[3].findtext("lyric[@number='2']/text") == "사랑"
    assert notes[3].findtext("lyric[@number='3']/text") == "schöneß"
    # 5. Rest lyric stripped & 0 DTD order violations
    assert notes[4].find("lyric") is None
    assert rep["dtd_order_violations"] == 0


def test_5line_unpitched_percussion_special_noteheads_and_choral_brackets() -> None:
    # 1. 5-line unpitched drum kit with weird notehead shapes, filled/parentheses attributes, and aliases
    drum_spec = {
        "part_id": "P1",
        "part_name": "Drum Set",
        "metadata": {"title": "Percussion Noteheads", "part_name": "Drum Set", "instrument_sound": "drum.group.set"},
        "n_staves": 1,
        "is_unpitched": True,
        "staff_lines": 5,
        "staves": [{"clef": "perc", "key_fifths": 4}],  # concert key must be omitted for unpitched!
        "measures": [
            {
                "global_m": 1,
                "time_sig": "4/4",
                "voices": [
                    {
                        "voice": 1,
                        "default_staff": 1,
                        "events": [
                            {"kind": "note", "unpitched_display": "G5", "type": "quarter", "notehead": "circled-x"},
                            {"kind": "note", "unpitched_display": "C5", "type": "quarter", "notehead": "open-diamond"},
                            {"kind": "note", "unpitched_display": "F5", "type": "quarter", "notehead": "filled-triangle", "notehead_parentheses": True},
                            {"kind": "note", "unpitched_display": "B4", "type": "quarter", "notehead": {"value": "slash", "filled": False}},
                        ],
                    }
                ],
            }
        ],
    }
    xml_d, rep_d = build_musicxml(drum_spec)
    assert rep_d["status"] == "OK" and rep_d["dtd_order_violations"] == 0, rep_d
    rd = ET.fromstring(xml_d)
    # No <key> emitted on unpitched percussion, MIDI channel 10 used, 5-line staff preserved (no staff-lines=1)
    assert rd.find(".//attributes/key") is None
    assert rd.find(".//attributes/staff-details") is None
    assert rd.findtext(".//midi-instrument/midi-channel") == "10"
    d_notes = rd.findall(".//measure[@number='1']/note")
    assert d_notes[0].findtext("notehead") == "circle-x"
    assert d_notes[1].findtext("notehead") == "diamond" and d_notes[1].find("notehead").get("filled") == "no"
    assert d_notes[2].findtext("notehead") == "triangle" and d_notes[2].find("notehead").get("filled") == "yes" and d_notes[2].find("notehead").get("parentheses") == "yes"
    assert d_notes[3].findtext("notehead") == "slash" and d_notes[3].find("notehead").get("filled") == "no"

    # 2. SATB choral full score groups Bass Voice with Soprano/Alto/Tenor (NOT strings!) & preserves cross-bar hyphens + placement='above'
    satb_specs = []
    for idx_v, pname in enumerate(["Soprano Voice", "Alto Voice", "Tenor Voice", "Bass Voice"], start=1):
        satb_specs.append({
            "part_id": f"P{idx_v}",
            "part_name": pname,
            "metadata": {"part_name": pname},
            "n_staves": 1,
            "staves": [{"clef": "G2" if idx_v < 4 else "F4", "key_fifths": 4}],
            "measures": [
                {
                    "global_m": 1,
                    "time_sig": "2/4",
                    "voices": [{
                        "voice": 1,
                        "default_staff": 1,
                        "events": [
                            {"kind": "note", "pitch": "E4", "type": "quarter", "lyrics": [{"number": 1, "syllabic": "begin", "text": "re", "placement": "above"}]},
                            {"kind": "note", "pitch": "F#4", "type": "quarter", "lyrics": [{"number": 1, "syllabic": "middle", "text": "gar"}]},
                        ],
                    }],
                },
                {
                    "global_m": 2,
                    "time_sig": "2/4",
                    "voices": [{
                        "voice": 1,
                        "default_staff": 1,
                        "events": [
                            {"kind": "note", "pitch": "G#4", "type": "half", "lyrics": [{"number": 1, "syllabic": "end", "text": "der"}]},
                        ],
                    }],
                },
            ],
        })
    xml_ch, rep_ch = build_multipart_musicxml({"title": "SATB Test"}, satb_specs)
    assert rep_ch["status"] == "OK" and rep_ch["dtd_order_violations"] == 0, rep_ch
    rch = ET.fromstring(xml_ch)
    # One choral bracket spanning all 4 voices
    pg_starts = rch.findall(".//part-list/part-group[@type='start']")
    assert len(pg_starts) == 1, len(pg_starts)
    p1_notes = rch.findall(".//part[@id='P1']//note")
    assert [n.findtext("lyric[@number='1']/syllabic") for n in p1_notes] == ["begin", "middle", "end"]
    assert p1_notes[0].find("lyric[@number='1']").get("placement") == "above"


def test_instrument_timbre_registry_and_large_orchestra_no_channel_collision() -> None:
    from app.music_instruments import CANONICAL_TIMBRE_MAP, INSTRUMENT_CATALOG, lookup_instrument_timbre

    # 1. Every entry in INSTRUMENT_CATALOG must have an explicit GM program + MusicXML sound
    for entry in INSTRUMENT_CATALOG:
        assert entry.canonical_en in CANONICAL_TIMBRE_MAP, f"Missing timbre for {entry.canonical_en}"

    # 2. Compound / rare / vocal / multilingual / family-disambiguated lookups
    assert lookup_instrument_timbre("Piccolo") == (73, "wind.flutes.flute.piccolo")
    assert lookup_instrument_timbre("Bass Clarinet") == (72, "wind.reed.clarinet.bass")
    assert lookup_instrument_timbre("Clarinet in Eb") == (72, "wind.reed.clarinet.eflat")
    assert lookup_instrument_timbre("English Horn") == (70, "wind.reed.english-horn")
    assert lookup_instrument_timbre("Celesta") == (9, "keyboard.celesta")
    assert lookup_instrument_timbre("Glockenspiel") == (10, "pitched-percussion.glockenspiel")
    assert lookup_instrument_timbre("Xylophone") == (14, "pitched-percussion.xylophone")
    assert lookup_instrument_timbre("Mandolin") == (26, "pluck.mandolin")
    assert lookup_instrument_timbre("Guitar") == (25, "pluck.guitar")
    assert lookup_instrument_timbre("Alto Saxophone") == (66, "wind.reed.saxophone.alto")
    assert lookup_instrument_timbre("Solo Soprano", family="vocal") == (53, "voice.soprano")
    assert lookup_instrument_timbre("Women's Choir", family="vocal") == (53, "voice.vocals")
    assert lookup_instrument_timbre("Der Mann", family="vocal") == (53, "voice.vocals")
    assert lookup_instrument_timbre("Altos", family="strings") == (42, "strings.viola")
    assert lookup_instrument_timbre("Alto", family="vocal") == (53, "voice.alto")
    assert lookup_instrument_timbre("Basses", family="strings") == (44, "strings.contrabass")
    assert lookup_instrument_timbre("Harfe") == (47, "pluck.harp")
    assert lookup_instrument_timbre("竖琴") == (47, "pluck.harp")

    # 3. >15 pitched parts must use multi-port <midi-device port="..."/> + <midi-channel> with zero (port, channel) collisions
    big_specs = []
    for idx in range(1, 19):
        big_specs.append({
            "part_id": f"P{idx}",
            "part_name": "Harp" if idx == 6 else f"Violin {idx}",
            "metadata": {
                "midi_program": 47 if idx == 6 else 41,
                "instrument_sound": "pluck.harp" if idx == 6 else "strings.violin",
            },
            "n_staves": 1,
            "staves": [{"clef": "G2", "key_fifths": 0}],
            "measures": [{
                "global_m": 1, "time_sig": "4/4",
                "voices": [{"voice": 1, "default_staff": 1, "events": [{"kind": "note", "pitch": "C4", "type": "whole"}]}],
            }],
        })
    xml_big, rep_big = build_multipart_musicxml({"title": "Big Orchestra"}, big_specs)
    assert rep_big["status"] == "OK" and rep_big["dtd_order_violations"] == 0, rep_big
    rb = ET.fromstring(xml_big)
    port_ch_pairs = []
    for sp in rb.findall(".//part-list/score-part"):
        dev = sp.find("midi-device")
        ch = sp.findtext("midi-instrument/midi-channel")
        assert dev is not None and dev.get("port"), f"Missing midi-device port on {sp.get('id')}"
        assert ch is not None and ch != "10", f"Invalid midi-channel on {sp.get('id')}: {ch}"
        port_ch_pairs.append((dev.get("port"), ch))
    assert len(port_ch_pairs) == 18 and len(set(port_ch_pairs)) == 18, f"Channel collision: {port_ch_pairs}"
    assert rb.find(".//score-part[@id='P1']/score-instrument/ensemble") is None
    assert rb.findtext(".//score-part[@id='P1']/score-instrument/instrument-name") == "Violin I"
    assert rb.findtext(".//score-part[@id='P1']/midi-instrument/midi-program") == "41"
    p6_prog = rb.findtext(".//score-part[@id='P6']/midi-instrument/midi-program")
    assert p6_prog == "47", p6_prog


def test_two_note_alternating_tremolo_vs_single_note_tremolo() -> None:
    import tempfile
    from fractions import Fraction
    from pathlib import Path
    from app.agent_step4_cli import audit_musicxml_integrity
    from app.step4_omr.schema import event_quarters, parse_tremolo
    from app.step4_omr.verifier import verify_measure

    # 1. parse_tremolo + event_quarters duration halving (and no double-halving)
    assert parse_tremolo({"tremolo": 3}) == (3, "single")
    assert parse_tremolo({"tremolo": 3, "tremolo_type": "start"}) == (3, "start")
    assert parse_tremolo({"tremolo": {"marks": 2, "type": "stop"}}) == (2, "stop")
    assert event_quarters({"kind": "note", "type": "whole", "tremolo": 3, "tremolo_type": "start"}) == Fraction(2, 1)
    assert event_quarters({"kind": "note", "type": "whole", "tremolo": 3, "tremolo_type": "stop"}) == Fraction(2, 1)
    assert event_quarters({"kind": "note", "type": "whole", "tremolo": 3, "tremolo_type": "single"}) == Fraction(4, 1)
    assert event_quarters({
        "kind": "note", "type": "whole", "tremolo": 3, "tremolo_type": "start",
        "tuplet": {"actual": 2, "normal": 1},
    }) == Fraction(2, 1)

    # 2. Compile M1 two-note alternating whole-note chord-to-note tremolo + M2 single-note tremolos
    spec = {
        "metadata": {"title": "Tremolo Semantics Test", "part_name": "Piano"},
        "n_staves": 1,
        "staves": [{"clef": "G2", "key_fifths": 4}],
        "measures": [
            {
                "global_m": 1,
                "time_sig": "4/4",
                "voices": [{
                    "voice": 1,
                    "default_staff": 1,
                    "events": [
                        {"kind": "note", "pitch": "G#4", "type": "whole", "tremolo": 3, "tremolo_type": "start"},
                        {"kind": "note", "pitch": "B4", "type": "whole", "chord": True},
                        {"kind": "note", "pitch": "G#5", "type": "whole", "tremolo": 3, "tremolo_type": "stop"},
                    ],
                }],
            },
            {
                "global_m": 2,
                "time_sig": "4/4",
                "voices": [{
                    "voice": 1,
                    "default_staff": 1,
                    "events": [
                        {"kind": "note", "pitch": "G#4", "type": "half", "tremolo": 3},
                        {"kind": "note", "pitch": "G#5", "type": "half", "tremolo": 3, "tremolo_type": "single"},
                    ],
                }],
            },
        ],
    }
    xml_out, rep = build_musicxml(spec)
    assert rep["status"] == "OK", rep
    assert rep["dtd_order_violations"] == 0, rep
    assert rep["tremolos_start_stop"] == [1, 1], rep
    root = ET.fromstring(xml_out)

    # M1: all 3 notes must have printed type 'whole', 2-beat duration, 2:1 time-modification, NO <tuplet>
    div = int(rep["divisions"])
    m1_notes = root.findall(".//measure[@number='1']/note")
    assert len(m1_notes) == 3
    for n in m1_notes:
        assert n.findtext("type") == "whole"
        assert int(n.findtext("duration")) == 2 * div
        tm = n.find("time-modification")
        assert tm is not None
        assert tm.findtext("actual-notes") == "2" and tm.findtext("normal-notes") == "1"
        assert n.find("./notations/tuplet") is None
    # <tremolo type='start'> on primary chord note only; none on <chord/>; <tremolo type='stop'> on 2nd note
    t0 = m1_notes[0].find("./notations/ornaments/tremolo")
    assert t0 is not None and t0.get("type") == "start" and t0.text == "3"
    assert m1_notes[1].find("chord") is not None
    assert m1_notes[1].find("./notations/ornaments/tremolo") is None
    t2 = m1_notes[2].find("./notations/ornaments/tremolo")
    assert t2 is not None and t2.get("type") == "stop" and t2.text == "3"

    # M2: single-note tremolos have NO time-modification and type='single'
    m2_notes = root.findall(".//measure[@number='2']/note")
    assert len(m2_notes) == 2
    for n in m2_notes:
        assert n.findtext("type") == "half"
        assert int(n.findtext("duration")) == 2 * div
        assert n.find("time-modification") is None
        tr = n.find("./notations/ornaments/tremolo")
        assert tr is not None and tr.get("type") == "single" and tr.text == "3"

    # 3. Audit integrity check on serialized MusicXML
    with tempfile.TemporaryDirectory() as td:
        xp = Path(td) / "trem.musicxml"
        xp.write_text(xml_out, encoding="utf-8")
        aud = audit_musicxml_integrity(xp)
        assert aud["unclosed_tremolos"] == 0 and aud["extra_tremolo_stops"] == 0, aud

    # 4. Verifier catches unpaired start / orphan stop
    v_ok = verify_measure(
        spec["measures"][0], active_ts_str="4/4", n_staves=1,
        is_unpitched=False, barline_trust="high", unit_trust="high",
    )
    assert not any(i.get("code") == "unpaired_tremolo" for i in v_ok["issues"]), v_ok
    bad_m = {
        "global_m": 1,
        "time_sig": "4/4",
        "voices": [{
            "voice": 1,
            "default_staff": 1,
            "events": [
                {"kind": "note", "pitch": "G#4", "type": "whole", "tremolo": 3, "tremolo_type": "start"},
                {"kind": "note", "pitch": "G#5", "type": "half"},
            ],
        }],
    }
    v_bad = verify_measure(
        bad_m, active_ts_str="4/4", n_staves=1,
        is_unpitched=False, barline_trust="high", unit_trust="high",
    )
    assert any(i.get("code") == "unpaired_tremolo" for i in v_bad["issues"]), v_bad


def test_measure_repeat_auto_stop_and_invalid_4a_clef_ignored() -> None:
    import tempfile
    from pathlib import Path
    from app.agent_step4_cli import audit_musicxml_integrity
    from app.step4_omr.pipeline import _is_valid_clef_code

    # 1. _is_valid_clef_code accepts real clefs and rejects 'other'/'unknown'/''
    assert _is_valid_clef_code("F4") is True
    assert _is_valid_clef_code("G2") is True
    assert _is_valid_clef_code("TAB") is True
    assert _is_valid_clef_code("perc") is True
    assert _is_valid_clef_code("other") is False
    assert _is_valid_clef_code("") is False
    assert _is_valid_clef_code(None) is False

    # 2. Consecutive % measure_repeat (M2, M3) MUST auto-emit <measure-repeat type="stop"/> on M4!
    #    And trailing % on the final bar (M5) MUST NOT trigger unclosed_measure_repeats!
    spec = {
        "metadata": {"title": "Measure Repeat Auto-Stop Test", "part_name": "Drum Set"},
        "n_staves": 1,
        "is_unpitched": True,
        "staff_type": "drum-kit",
        "staves": [{"clef": "perc", "key_fifths": 0}],
        "measures": [
            {"global_m": 1, "time_sig": "4/4", "voices": [{"voice": 1, "default_staff": 1, "events": [{"kind": "note", "drum_piece": "snare", "type": "whole"}]}]},
            {"global_m": 2, "time_sig": "4/4", "measure_repeat": 1, "voices": [{"voice": 1, "default_staff": 1, "events": [{"kind": "measure_rest", "staff": 1}]}]},
            {"global_m": 3, "time_sig": "4/4", "measure_repeat": 1, "voices": [{"voice": 1, "default_staff": 1, "events": [{"kind": "measure_rest", "staff": 1}]}]},
            {"global_m": 4, "time_sig": "4/4", "voices": [{"voice": 1, "default_staff": 1, "events": [{"kind": "note", "drum_piece": "kick", "type": "whole"}]}]},
            {"global_m": 5, "time_sig": "4/4", "measure_repeat": 1, "voices": [{"voice": 1, "default_staff": 1, "events": [{"kind": "measure_rest", "staff": 1}]}]},
        ],
    }
    xml_out, rep = build_musicxml(spec)
    assert rep["status"] == "OK" and rep["dtd_order_violations"] == 0, rep
    root = ET.fromstring(xml_out)
    m2_mr = root.findall(".//measure[@number='2']//measure-style/measure-repeat")
    m3_mr = root.findall(".//measure[@number='3']//measure-style/measure-repeat")
    m4_mr = root.findall(".//measure[@number='4']//measure-style/measure-repeat")
    m5_mr = root.findall(".//measure[@number='5']//measure-style/measure-repeat")
    assert len(m2_mr) == 1 and m2_mr[0].get("type") == "start" and m2_mr[0].text == "1"
    assert len(m3_mr) == 0, "Consecutive repeat bar should stay open without duplicate start"
    assert len(m4_mr) == 1 and m4_mr[0].get("type") == "stop", "Normal bar M4 must auto-emit stop"
    assert len(m5_mr) == 1 and m5_mr[0].get("type") == "start"

    with tempfile.TemporaryDirectory() as td:
        xp = Path(td) / "mrep.musicxml"
        xp.write_text(xml_out, encoding="utf-8")
        aud = audit_musicxml_integrity(xp)
        assert aud["unclosed_measure_repeats"] == 0, aud


if __name__ == "__main__":
    test_grand2_chords_multivoice_cross_staff()
    test_1line_unpitched_percussion_and_tuplets()
    test_unmeasured_cadenza_and_paired_notations()
    test_duplicate_voice_ids_across_staves_auto_remapped()
    test_repeat_barlines_and_tie_beam_sanitizers()
    test_metric_beaming_2_4_and_tuplet_split_and_slur_placement()
    test_continuous_spanners_8va_dashes_wedge_and_pedal_glyph()
    test_midbar_spanner_stop_restart_and_unpitched_accidental_strip()
    test_multipart_full_score_brackets_transpose_and_alignment()
    test_multilingual_lyrics_syllabic_elision_melisma_and_bilingual()
    test_5line_unpitched_percussion_special_noteheads_and_choral_brackets()
    test_instrument_timbre_registry_and_large_orchestra_no_channel_collision()
    test_two_note_alternating_tremolo_vs_single_note_tremolo()
    test_measure_repeat_auto_stop_and_invalid_4a_clef_ignored()
    print("ALL_XML_COMPILER_TESTS_PASSED")
