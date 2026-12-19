"""Unit tests for Step 5 deterministic full-score synthesis & multi-track alignment."""
from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.step4_omr.xml_compiler import build_musicxml
from app.step5_synth.synthesizer import (
    _arbitrate_global_skeleton,
    _balance_track_wedges_exact,
    _convert_part_spec_to_concert_pitch,
    _stitch_cross_boundary_continuity,
    _transpose_pitch_str,
    decondense_measure_to_tracks,
    run_step5_synthesis,
)


def _ev(pitch: str | None, dur: str = "quarter", **extra):
    if pitch is None:
        return {"kind": "rest", "dur": dur, **extra}
    return {"kind": "note", "pitch": pitch, "dur": dur, **extra}


def _bar(gm: int, events: list[dict], *, time_sig: str = "4/4", voice: int = 1, **extra):
    return {
        "m": gm,
        "global_m": gm,
        "time_sig": time_sig,
        "voices": [{"voice": voice, "staff": 1, "events": events}],
        **extra,
    }


def test_decondense_owner_header_and_chords():
    track_ids = ["P04", "P05", "P06"]
    track_names = ["Oboe 1", "Oboe 2", "Oboe 3"]

    # 1) Explicit owner tags route events cleanly to P04 / P05 and pad P06 with measure rest
    m_owner = {
        "m": 1,
        "global_m": 1,
        "time_sig": "4/4",
        "voices": [
            {"voice": 1, "staff": 1, "owner": "P04", "events": [_ev("G5", "whole")]},
            {"voice": 2, "staff": 1, "owner": "P05", "events": [_ev("E5", "whole")]},
        ],
    }
    split_owner = decondense_measure_to_tracks(m_owner, track_ids, track_names)
    assert split_owner["P04"]["voices"][0]["events"][0]["pitch"] == "G5"
    assert split_owner["P05"]["voices"][0]["events"][0]["pitch"] == "E5"
    assert split_owner["P06"]["voices"][0]["events"][0]["kind"] == "measure_rest"

    # 2) Header seat cue ('III.') routes single-voice line to the 3rd track only
    m_seat = {
        "m": 2,
        "global_m": 2,
        "time_sig": "4/4",
        "header_directions": [{"words": "III."}],
        "voices": [{"voice": 1, "staff": 1, "events": [_ev("C5", "whole")]}],
    }
    split_seat = decondense_measure_to_tracks(m_seat, track_ids, track_names)
    assert split_seat["P04"]["voices"][0]["events"][0]["kind"] == "measure_rest"
    assert split_seat["P05"]["voices"][0]["events"][0]["kind"] == "measure_rest"
    assert split_seat["P06"]["voices"][0]["events"][0]["pitch"] == "C5"

    # 3) Chord descending pitch split across 2 tracks (Step 4 IR uses sequential chord=True events)
    m_chord = {
        "m": 3,
        "global_m": 3,
        "time_sig": "4/4",
        "voices": [
            {"voice": 1, "staff": 1, "events": [_ev("C5", "whole"), _ev("E5", "whole", chord=True)]}
        ],
    }
    split_chord = decondense_measure_to_tracks(m_chord, ["P08", "P09"], ["Clarinet 1", "Clarinet 2"])
    assert split_chord["P08"]["voices"][0]["events"][0]["pitch"] == "E5"
    assert split_chord["P09"]["voices"][0]["events"][0]["pitch"] == "C5"

    # 4) 'a 2' duplicates line onto both tracks
    m_a2 = {
        "m": 4,
        "global_m": 4,
        "time_sig": "4/4",
        "header_directions": [{"words": "a 2"}],
        "voices": [{"voice": 1, "staff": 1, "events": [_ev("D5", "whole")]}],
    }
    split_a2 = decondense_measure_to_tracks(m_a2, ["P08", "P09"], ["Clarinet 1", "Clarinet 2"])
    assert split_a2["P08"]["voices"][0]["events"][0]["pitch"] == "D5"
    assert split_a2["P09"]["voices"][0]["events"][0]["pitch"] == "D5"


def test_arbitrate_global_skeleton_consensus_barlines_and_dedup():
    step4c = {
        "units": [
            {
                "unit_id": "u1",
                "measures": [
                    _bar(
                        1,
                        [_ev("C4", "whole")],
                        time_sig="3/4",
                        right_barline="light-light",
                        header_directions=[{"type": "rehearsal", "text": "A"}, {"words": "Sehr rasch"}],
                    ),
                ],
            },
            {
                "unit_id": "u2",
                "measures": [
                    _bar(
                        1,
                        [_ev("G4", "whole")],
                        time_sig="3/4",
                        right_barline="light-light",
                        header_directions=[{"type": "rehearsal", "text": "A"}, {"text": "Sehr rasch"}],
                    ),
                ],
            },
            {
                "unit_id": "u3",
                "measures": [
                    _bar(1, [_ev("E4", "whole")], time_sig="4/4"),
                ],
            },
        ]
    }
    skel = _arbitrate_global_skeleton([1], step4c, {"pages": []})
    assert skel["time_sig_by_gm"][1] == "3/4"
    assert skel["ts_disagreement_bars"] == 1
    assert skel["right_barline_by_gm"][1] == "light-light"
    assert skel["global_dirs_dedup_removed"] == 2
    assert len(skel["global_dirs_by_gm"][1]) == 2


def test_cross_boundary_tie_and_lyric_hyphen_stitching():
    m1 = _bar(
        4,
        [_ev("A4", "whole", tie="start", lyrics=[{"syllabic": "begin", "text": "Lie"}])],
        time_sig="4/4",
    )
    m2 = _bar(
        5,
        [_ev("A4", "whole", lyrics=[{"syllabic": "single", "text": "be"}])],
        time_sig="4/4",
    )
    res = _stitch_cross_boundary_continuity([m1, m2], boundary_gms={4})
    assert res["ties_stitched"] == 1
    assert res["lyric_hyphens_stitched"] == 1
    assert m2["voices"][0]["events"][0]["tie"] == "stop"
    assert m2["voices"][0]["events"][0]["lyrics"][0]["syllabic"] == "end"


def test_balance_track_wedges_multivoice_and_hairpin_switch():
    m1 = {
        "m": 1,
        "global_m": 1,
        "time_sig": "4/4",
        "voices": [
            {
                "voice": 1,
                "staff": 1,
                "events": [
                    _ev("C5", "half", directions_before=[{"type": "wedge", "wedge_type": "crescendo", "number": 1}]),
                    _ev("D5", "half", directions_before=[{"type": "wedge", "wedge_type": "diminuendo", "number": 1}]),
                ],
            },
            {
                "voice": 2,
                "staff": 1,
                "events": [
                    _ev("E4", "half", directions_before=[{"type": "wedge", "wedge_type": "diminuendo", "number": 1}]),
                    _ev("F4", "half", directions_after=[{"type": "wedge", "wedge_type": "stop", "number": 1}]),
                ],
            },
        ],
    }
    fixed = _balance_track_wedges_exact([m1])
    assert fixed >= 2  # auto-stop between <> in voice 1 + auto-close at end of voice 1

    # Verify voice 1 and voice 2 got distinct non-overlapping wedge numbers and exact start==stop counts
    starts, stops = 0, 0
    v1_nums, v2_nums = set(), set()
    for v in m1["voices"]:
        for ev in v["events"]:
            for d in (ev.get("directions_before") or []) + (ev.get("directions_after") or []):
                if d.get("type") == "wedge":
                    if d["wedge_type"] in ("crescendo", "diminuendo"):
                        starts += 1
                    elif d["wedge_type"] == "stop":
                        stops += 1
                    if v["voice"] == 1:
                        v1_nums.add(d["number"])
                    elif v["voice"] == 2:
                        v2_nums.add(d["number"])
    assert starts == stops == 3
    assert v1_nums and v2_nums and v1_nums.isdisjoint(v2_nums)


def test_concert_pitch_transposition_and_midpiece_transpose_dtd():
    # Clarinet in Bb: written C5 -> sounding Bb4 (-2 chromatic, -1 diatonic)
    assert _transpose_pitch_str("C5", diatonic=-1, chromatic=-2) == "Bb4"
    # Horn in F: written C5 -> sounding F4 (-7 chromatic, -4 diatonic)
    assert _transpose_pitch_str("C5", diatonic=-4, chromatic=-7) == "F4"

    spec = {
        "part_id": "P08",
        "part_name": "Clarinet in Bb",
        "n_staves": 1,
        "staves": [{"staff": 1, "clef": {"sign": "G", "line": 2}, "key_fifths": 2}],  # written D major -> sounding C major (0 fifths)
        "time_sig": "4/4",
        "transpose": {"diatonic": -1, "chromatic": -2, "octave_change": 0},
        "measures": [
            _bar(1, [_ev("D5", "whole")], time_sig="4/4"),
            _bar(
                2,
                [_ev("A4", "whole")],
                time_sig="4/4",
                attributes_changes=[
                    {"at_event_idx": 0, "staff": 1, "transpose": {"diatonic": -2, "chromatic": -3, "octave_change": 0}}
                ],
            ),
        ],
    }
    # First verify mid-piece <transpose> compiles with 0 DTD violations
    xml_written, rep_written = build_musicxml(spec)
    assert rep_written["dtd_order_violations"] == 0
    assert "<chromatic>-3</chromatic>" in xml_written

    # Then verify concert-pitch conversion removes transpose and shifts pitches & key
    c_spec = _convert_part_spec_to_concert_pitch(spec)
    assert c_spec["transpose"] is None
    assert c_spec["staves"][0]["key_fifths"] == 0
    assert c_spec["measures"][0]["voices"][0]["events"][0]["pitch"] == "C5"
    # Bar 2 used Clarinet in A (-3 chromatic, -2 diatonic): written A4 -> sounding F#4
    assert c_spec["measures"][1]["voices"][0]["events"][0]["pitch"] == "F#4"


def test_run_step5_synthesis_end_to_end_dynamic_dropped_and_condensed(tmp_path: Path):
    step4_dir = tmp_path / "step4_omr"
    step4_dir.mkdir(parents=True)

    # Synthetic 2-page orchestral excerpt matching Step 2 + Step 3 + Step 4c schemas:
    # Page 1 System 1 (M1..M2): P01+P02 condensed onto 1 staff; P03 (Clarinet in Bb) silent/dropped!
    # Page 2 System 1 (M3..M4): P01 alone; P02 dropped; P03 enters!
    step2 = {
        "metadata": {"title": "Synthetic Symphony", "composer": "Test Composer"},
        "tracks": [
            {"track_id": "P01", "name": "Flute 1", "abbreviation": "Fl. 1", "staves": 1, "family": "woodwind", "transposition": "C"},
            {"track_id": "P02", "name": "Flute 2", "abbreviation": "Fl. 2", "staves": 1, "family": "woodwind", "transposition": "C"},
            {
                "track_id": "P03",
                "name": "Clarinet in Bb",
                "abbreviation": "Cl. Bb",
                "staves": 1,
                "family": "woodwind",
                "transposition_segments": [{"diatonic": -1, "chromatic": -2, "octave_change": 0}],
            },
        ],
        "pages": [
            {
                "page_no": 1,
                "systems": [{"system_idx": 1, "time_signatures": [{"value": "4/4"}]}],
                "resolved_staves": [{"staff_id": 1, "clef": "treble"}],
            },
            {
                "page_no": 2,
                "systems": [{"system_idx": 1, "time_signatures": [{"value": "4/4"}]}],
                "resolved_staves": [{"staff_id": 1, "clef": "treble"}, {"staff_id": 2, "clef": "treble"}],
            },
        ],
    }
    (tmp_path / "step2_roster.json").write_text(json.dumps(step2), encoding="utf-8")

    step3 = {
        "pages": [
            {
                "page_no": 1,
                "systems": [{"system_idx": 1, "measure_count": 2, "global_m_start": 1, "global_m_end": 2}],
                "units": [
                    {
                        "system_idx": 1,
                        "unit_idx": 1,
                        "track_ids": ["P01", "P02"],
                        "track_names": ["Flute 1", "Flute 2"],
                        "staff_ids": [1],
                        "n_staves": 1,
                        "measure_count": 2,
                    }
                ],
            },
            {
                "page_no": 2,
                "systems": [{"system_idx": 1, "measure_count": 2, "global_m_start": 3, "global_m_end": 4}],
                "units": [
                    {
                        "system_idx": 1,
                        "unit_idx": 1,
                        "track_ids": ["P01"],
                        "track_names": ["Flute 1"],
                        "staff_ids": [1],
                        "n_staves": 1,
                        "measure_count": 2,
                    },
                    {
                        "system_idx": 1,
                        "unit_idx": 2,
                        "track_ids": ["P03"],
                        "track_names": ["Clarinet in Bb"],
                        "staff_ids": [2],
                        "n_staves": 1,
                        "measure_count": 2,
                    },
                ],
            },
        ]
    }
    (tmp_path / "step3_page_layout.json").write_text(json.dumps(step3), encoding="utf-8")

    step4c = {
        "units": [
            {
                "unit_key": "p001_s01_u01",
                "page_no": 1,
                "system_idx": 1,
                "track_ids": ["P01", "P02"],
                "track_names": ["Flute 1", "Flute 2"],
                "n_staves": 1,
                "staves": [{"staff": 1, "clef": {"sign": "G", "line": 2}}],
                "measures": [
                    {
                        "m": 1,
                        "global_m": 1,
                        "time_sig": "4/4",
                        "voices": [
                            {"voice": 1, "staff": 1, "owner": "P01", "events": [_ev("G5", "whole")]},
                            {"voice": 2, "staff": 1, "owner": "P02", "events": [_ev("E5", "whole")]},
                        ],
                    },
                    {
                        "m": 2,
                        "global_m": 2,
                        "time_sig": "4/4",
                        "voices": [
                            {"voice": 1, "staff": 1, "owner": "P01", "events": [_ev("A5", "whole", tie="start")]},
                            {"voice": 2, "staff": 1, "owner": "P02", "events": [_ev("F5", "whole")]},
                        ],
                    },
                ],
            },
            {
                "unit_key": "p002_s01_u01",
                "page_no": 2,
                "system_idx": 1,
                "track_ids": ["P01"],
                "track_names": ["Flute 1"],
                "n_staves": 1,
                "staves": [{"staff": 1, "clef": {"sign": "G", "line": 2}}],
                "measures": [
                    _bar(3, [_ev("A5", "whole")], time_sig="4/4"),
                    _bar(4, [_ev("G5", "whole")], time_sig="4/4", right_barline="light-heavy"),
                ],
            },
            {
                "unit_key": "p002_s01_u02",
                "page_no": 2,
                "system_idx": 1,
                "track_ids": ["P03"],
                "track_names": ["Clarinet in Bb"],
                "n_staves": 1,
                "staves": [{"staff": 1, "clef": {"sign": "G", "line": 2}}],
                "measures": [
                    _bar(3, [_ev("D5", "whole")], time_sig="4/4"),
                    _bar(4, [_ev("C5", "whole")], time_sig="4/4", right_barline="light-heavy"),
                ],
            },
        ]
    }
    (step4_dir / "step4c_verified.json").write_text(json.dumps(step4c), encoding="utf-8")

    rep = run_step5_synthesis(tmp_path)
    assert rep["parts_total"] == 3
    assert rep["global_measures_total"] == 4
    assert rep["decondensed_units"] == 1
    assert rep["padded_rest_bars"] == 4  # P02 M3-M4 + P03 M1-M2
    assert rep["ties_stitched"] == 1  # P01 A5 across M2 -> M3 page boundary
    assert rep["full_score"]["dtd_order_violations"] == 0
    assert rep["concert_score"] is not None
    assert rep["concert_score"]["dtd_order_violations"] == 0
    assert rep["parts_zip"] is not None
    assert rep["parts_zip"]["count"] == 3

    # Inspect generated full score XML structure strictly
    full_path = Path(rep["full_score"]["path"])
    assert full_path.is_file() and full_path.name.endswith("_移调总谱_已转回放记号.musicxml"), full_path.name
    full_xml = ET.parse(full_path).getroot()
    parts = full_xml.findall("part")
    assert [p.get("id") for p in parts] == ["P01", "P02", "P03"]
    for p in parts:
        ms = [m.get("number") for m in p.findall("measure")]
        assert ms == ["1", "2", "3", "4"]

    # Verify ZIP contains all 3 individual aligned parts
    zip_path = Path(rep["parts_zip"]["path"])
    assert zip_path.is_file() and zip_path.name.endswith("_全部分谱_已转回放记号.zip"), zip_path.name
    with zipfile.ZipFile(zip_path, "r") as zf:
        assert len(zf.namelist()) == 3


import unittest
from app.step4_omr.xml_compiler import build_multipart_musicxml
from app.step5_synth.synthesizer import _normalize_global_measure_structure


class TestStep5BarStructureNormalizer(unittest.TestCase):
    def _note(self, pitch: str, ntype: str, dots: int = 0, **extra):
        return {"kind": "note", "pitch": pitch, "type": ntype, "dots": dots, **extra}

    def _rest(self, ntype: str, dots: int = 0, **extra):
        return {"kind": "rest", "type": ntype, "dots": dots, **extra}

    def _m(self, gm: int, voices: list[dict], *, time_sig: str = "3/4", **extra):
        return {"global_m": gm, "number": gm, "time_sig": time_sig, "voices": voices, **extra}

    def test_global_2x_3x_split_with_tie_and_adjacent_underfull_merge(self) -> None:
        # 5 original bars in 3/4 (bar_q = 3.0):
        #   m.1: exact 6.0 (2x) — Violin has a half note crossing beat 3.0 (beat 2..4) -> tie-split into quarter+quarter!
        #        Piano has 2 dotted halves; Cello is padded measure_rest -> duplicated to 2 measure_rest bars!
        #   m.2 + m.3: fake barline inside 1 bar — Violin splits 2.5 + 0.5, Piano splits 2.0 + 1.0, Cello padded rest -> merged!
        #   m.4: exact 9.0 (3x) across all active parts -> split into 3 bars!
        #   m.5: normal 3.0 bar (across system break from m.4, stays untouched).
        # Expected final bars: 2 + 1 + 3 + 1 = 7 bars, 100% beat exact (21/21 slots)!
        vln_ms = [
            self._m(1, [{"voice": 1, "default_staff": 1, "events": [
                self._note("C5", "half"),       # beats 0..2
                self._note("D5", "half"),       # beats 2..4 (CROSSES beat 3.0!)
                self._note("E5", "half"),       # beats 4..6
            ]}]),
            self._m(2, [{"voice": 1, "default_staff": 1, "events": [
                self._note("F5", "half"),       # 2.0
                self._note("G5", "eighth"),     # 0.5 -> total 2.5
            ]}]),
            self._m(3, [{"voice": 1, "default_staff": 1, "events": [
                self._note("A5", "eighth"),     # 0.5 -> 2.5 + 0.5 = 3.0
            ]}]),
            self._m(4, [{"voice": 1, "default_staff": 1, "events": [
                self._note("G5", "half", 1),
                self._note("F5", "half", 1),
                self._note("E5", "half", 1),
            ]}]),
            self._m(5, [{"voice": 1, "default_staff": 1, "events": [self._note("C5", "half", 1)]}], right_barline="light-heavy"),
        ]
        pno_ms = [
            self._m(1, [{"voice": 1, "default_staff": 1, "events": [
                self._note("C4", "half", 1),
                self._note("G4", "half", 1),
            ]}]),
            self._m(2, [{"voice": 1, "default_staff": 1, "events": [
                self._note("F4", "quarter"),
                self._note("A4", "quarter"),    # total 2.0
            ]}]),
            self._m(3, [{"voice": 1, "default_staff": 1, "events": [
                self._note("C5", "quarter"),    # total 1.0 -> 2.0 + 1.0 = 3.0
            ]}]),
            self._m(4, [{"voice": 1, "default_staff": 1, "events": [
                self._note("G4", "quarter"), self._rest("half"),
                self._note("F4", "quarter"), self._rest("half"),
                self._note("E4", "quarter"), self._rest("half"),
            ]}]),
            self._m(5, [{"voice": 1, "default_staff": 1, "events": [self._note("C4", "half", 1)]}], right_barline="light-heavy"),
        ]
        cel_ms = [
            self._m(gm, [{"voice": 1, "default_staff": 1, "events": [{"kind": "measure_rest", "staff": 1}]}], _step5_padded_rest=True)
            for gm in range(1, 6)
        ]

        specs = [
            {"part_id": "P01", "part_name": "Violin", "n_staves": 1, "staves": [{"clef": "G2", "key_fifths": 0}], "measures": vln_ms, "disable_2x_bar_split": True},
            {"part_id": "P02", "part_name": "Piano", "n_staves": 1, "staves": [{"clef": "G2", "key_fifths": 0}], "measures": pno_ms, "disable_2x_bar_split": True},
            {"part_id": "P03", "part_name": "Cello", "n_staves": 1, "staves": [{"clef": "F4", "key_fifths": 0}], "measures": cel_ms, "disable_2x_bar_split": True},
        ]
        step3_doc = {
            "pages": [{
                "page_no": 1, "width": 1600, "height": 2200,
                "systems": [
                    {"system_idx": 1, "y0": 100, "sp": 10.0, "global_m_start": 1, "global_m_end": 4, "measure_boxes": [[100, 500], [500, 620], [620, 700], [700, 1450]]},
                    {"system_idx": 2, "y0": 600, "sp": 10.0, "global_m_start": 5, "global_m_end": 5, "measure_boxes": [[100, 500]]},
                ],
            }]
        }
        skeleton = {"global_dirs_by_gm": {1: [{"type": "tempo", "text": "Allegro"}], 4: [{"type": "rehearsal", "text": "A"}]}}
        s3_new, summary, final_gms = _normalize_global_measure_structure(specs, step3_doc, {4}, skeleton)

        self.assertEqual(summary["split_count"], 2)
        self.assertEqual(summary["merged_count"], 1)
        self.assertEqual(summary["original_measures_total"], 5)
        self.assertEqual(summary["final_measures_total"], 7)
        self.assertEqual(final_gms, [1, 2, 3, 4, 5, 6, 7])

        # Verify tie-split on Violin m.1 -> m.1 & m.2 (D5 half split into D5 quarter tie-start + D5 quarter tie-stop)
        v_m1_last = specs[0]["measures"][0]["voices"][0]["events"][-1]
        v_m2_first = specs[0]["measures"][1]["voices"][0]["events"][0]
        self.assertEqual(v_m1_last["pitch"], "D5")
        self.assertEqual(v_m1_last["type"], "quarter")
        self.assertIn("start", v_m1_last.get("ties") or [])
        self.assertEqual(v_m2_first["pitch"], "D5")
        self.assertEqual(v_m2_first["type"], "quarter")
        self.assertIn("stop", v_m2_first.get("ties") or [])

        # Verify step3_layout_doc remapped cleanly (System 1 now covers 1..6 with 6 boxes; System 2 covers 7..7)
        sy1 = s3_new["pages"][0]["systems"][0]
        sy2 = s3_new["pages"][0]["systems"][1]
        self.assertEqual((sy1["global_m_start"], sy1["global_m_end"], len(sy1["measure_boxes"])), (1, 6, 6))
        self.assertEqual((sy2["global_m_start"], sy2["global_m_end"], len(sy2["measure_boxes"])), (7, 7, 1))
        # Verify merged box for m.2+m.3 spans [500, 700]
        self.assertEqual(sy1["measure_boxes"][2], [500.0, 700.0])
        # Verify global_dirs_by_gm remapped m.4 -> m.4 (since +1 split -1 merge = net 0 before m.4!)
        self.assertIn(4, skeleton["global_dirs_by_gm"])

        # Compile full multipart MusicXML -> MUST be status OK, 21/21 beat exact, 0 DTD violations, 0 residual errors!
        _xml, rep = build_multipart_musicxml({"title": "Test"}, specs)
        self.assertEqual(rep["status"], "OK")
        self.assertEqual(rep["measures_total"], 21)
        self.assertEqual(rep["measures_beat_exact"], 21)
        self.assertEqual(rep["residual_beat_error_measures"], 0)
        self.assertEqual(rep["dtd_order_violations"], 0)

    def test_no_merge_across_system_break_or_repeat_and_residual_error_reporting(self) -> None:
        # Two underfull bars separated by a system break (sys_end_gms={1}) MUST NOT merge,
        # and build_multipart_musicxml MUST explicitly list the residual beat errors & cross-part spread!
        specs = [
            {
                "part_id": "P01", "part_name": "Violin", "n_staves": 1,
                "staves": [{"clef": "G2", "key_fifths": 0}], "disable_2x_bar_split": True,
                "measures": [
                    self._m(1, [{"voice": 1, "default_staff": 1, "events": [self._note("C5", "half")]}]),       # 2.0 != 3.0
                    self._m(2, [{"voice": 1, "default_staff": 1, "events": [self._note("D5", "quarter")]}]),    # 1.0 != 3.0
                ],
            },
            {
                "part_id": "P02", "part_name": "Cello", "n_staves": 1,
                "staves": [{"clef": "F4", "key_fifths": 0}], "disable_2x_bar_split": True,
                "measures": [
                    self._m(1, [{"voice": 1, "default_staff": 1, "events": [self._note("C3", "quarter", 1)]}]), # 1.5 != 3.0
                    self._m(2, [{"voice": 1, "default_staff": 1, "events": [self._note("G2", "quarter", 1)]}]), # 1.5 != 3.0
                ],
            },
        ]
        _, summary, _ = _normalize_global_measure_structure(specs, None, {1}, {"global_dirs_by_gm": {}})
        self.assertEqual(summary["merged_count"], 0)
        _xml, rep = build_multipart_musicxml({"title": "Residual Test"}, specs)
        self.assertEqual(rep["status"], "WARN")
        self.assertEqual(rep["residual_beat_error_measures"], 2)
        errs = rep["residual_beat_errors"]
        self.assertEqual([e["global_m"] for e in errs], [1, 2])
        # Bar 1: Violin=2.0 vs Cello=1.5 -> cross_part_spread_q == 0.5
        self.assertAlmostEqual(errs[0]["cross_part_spread_q"], 0.5, places=3)
        self.assertEqual(len(errs[0]["parts"]), 2)
