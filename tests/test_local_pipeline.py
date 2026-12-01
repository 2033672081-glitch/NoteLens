"""Unit tests for pure-local Step 2 roster builder & Step 4 'local' tier (0 API calls)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.llm_config import DEFAULT_CONFIG, resolved_step4_preset
from app.step2_local_roster import (
    _parse_local_players_from_label,
    _parse_local_transposition_from_label,
    _resplit_keyboard_page_anchors,
    rescan_single_page_local,
)
from app.step4_omr.local_reader import _convert_unit_anchors_to_measures, run_step4b_local
from app.step4_omr.schema import StaffPrior, Step4UnitJob


def _make_job(
    *,
    unit_key: str = "p001_s01_u01",
    n_staves: int = 1,
    is_unpitched: bool = False,
    time_sigs: list | None = None,
) -> Step4UnitJob:
    staves = [
        StaffPrior(
            staff_local_idx=i,
            staff_id=i,
            y0=100.0 * i,
            y1=100.0 * i + 40.0,
            x0=100.0,
            x1=900.0,
            sp=10.0,
            staff_type="1-line" if is_unpitched else "5-line",
            clef="perc" if is_unpitched else ("G2" if i == 1 else "F4"),
            key_fifths=0,
        )
        for i in range(1, n_staves + 1)
    ]
    return Step4UnitJob(
        unit_key=unit_key,
        layout_run_id="test_layout",
        source_roster_revision=1,
        page_no=1,
        system_idx=1,
        unit_idx=1,
        unit_kind="grand" if n_staves >= 2 else "single",
        staff_type="1-line" if is_unpitched else "5-line",
        is_grand=n_staves >= 2,
        is_unpitched=is_unpitched,
        all_rest=False,
        label_zh="测试",
        canonical_instrument="Piano" if n_staves >= 2 else ("Snare Drum" if is_unpitched else "Flute"),
        players=["Piano"] if n_staves >= 2 else ["Flute 1"],
        track_ids=["P01"],
        transposition_segments=[],
        staves=staves,
        clean_path=Path("dummy_clean.png"),
        ghost_path=Path("dummy_ghost.png"),
        clean_bbox_px=[0, 0, 800, 120],
        ghost_bbox_px=[0, 0, 800, 120],
        roi_bbox_px=[0, 0, 800, 120],
        barline_xs=[100.0, 500.0, 900.0],
        measure_boxes=[[100.0, 0.0, 500.0, 120.0], [500.0, 0.0, 900.0, 120.0]],
        global_m_start=1,
        global_m_end=2,
        windows=[],
        time_signatures_prior=time_sigs or [],
        concert_key_fifths_prior=[],
        tempos_prior=[],
        rehearsal_marks_prior=[],
        inline_changes=[],
        doubts=[],
        barline_trust="high",
        unit_trust="high",
    )


def test_local_preset_resolution():
    p = resolved_step4_preset(DEFAULT_CONFIG, preset_override="local")
    assert p["preset"] == "local"
    assert p["local_only"] is True
    assert p["ghost_max_rounds"] == 0
    assert p["dual_image"] is False


def test_local_step2_label_parsers():
    assert _parse_local_players_from_label("Flute", "Flauti I. II.") == ["Flute 1", "Flute 2"]
    assert _parse_local_players_from_label("Violin", "Violino II") == ["Violin II"]
    assert _parse_local_players_from_label("Piano", "Klavier") == ["Piano"]
    assert _parse_local_transposition_from_label("Clarinetti in Bb", None) == "Bb"
    assert _parse_local_transposition_from_label("Corni in F", None) == "F"
    assert _parse_local_transposition_from_label("Clarinetti in A", None) == "A"


def test_resplit_keyboard_page_drops_fake_1line_and_splits_merged_systems():
    from dataclasses import dataclass

    @dataclass
    class _Anc:
        staff_id: int
        system_idx: int
        staff_type: str
        y0: float
        y1: float
        sp: float = 10.8

    # Mirrors real Ravel Jeux d'eau P6 where 2 fake 1-line lines glued systems 4 & 5 into 6 staves
    ancs = [
        _Anc(1, 1, "5-line", 234.0, 276.6),
        _Anc(2, 1, "5-line", 385.0, 428.0),
        _Anc(3, 2, "5-line", 617.6, 661.4),
        _Anc(4, 2, "5-line", 770.5, 813.4),
        _Anc(5, 3, "5-line", 1014.6, 1062.6),
        _Anc(6, 3, "5-line", 1167.0, 1209.5),
        _Anc(7, 4, "5-line", 1400.4, 1444.1),
        _Anc(8, 4, "1-line", 1453.5, 1466.5),
        _Anc(9, 4, "5-line", 1552.0, 1594.5),
        _Anc(10, 4, "1-line", 1721.5, 1734.5),
        _Anc(11, 4, "5-line", 1784.5, 1828.0),
        _Anc(12, 4, "5-line", 1949.0, 1991.5),
    ]
    cleaned, dropped, _, promoted = _resplit_keyboard_page_anchors(ancs)
    assert dropped == 2
    assert promoted == []
    assert len(cleaned) == 10
    assert [a.system_idx for a in cleaned] == [1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    assert [a.staff_id for a in cleaned] == list(range(1, 11))

    # Mirrors real Ravel Jeux d'eau P7 where sid 3 & 5 sit at full inter-staff spacing (153px / 144px)
    # and are REAL 5-line right-hand staves degraded to 1-line: must PROMOTE, never delete!
    ancs_p7 = [
        _Anc(1, 1, "5-line", 234.8, 276.8),
        _Anc(2, 1, "5-line", 383.0, 425.9),
        _Anc(3, 2, "1-line", 617.5, 630.5),
        _Anc(4, 2, "5-line", 783.5, 827.2),
        _Anc(5, 3, "1-line", 1027.5, 1040.5),
        _Anc(6, 3, "5-line", 1184.5, 1228.1),
        _Anc(7, 4, "5-line", 1427.0, 1470.0),
        _Anc(8, 4, "5-line", 1578.0, 1621.0),
        _Anc(9, 5, "5-line", 1801.0, 1844.0),
        _Anc(10, 5, "5-line", 1957.0, 2000.0),
    ]
    cleaned7, dropped7, _, promoted7 = _resplit_keyboard_page_anchors(ancs_p7)
    assert dropped7 == 0
    assert promoted7 == [3, 5]
    assert len(cleaned7) == 10
    assert all(a.staff_type == "5-line" for a in cleaned7)
    assert [a.system_idx for a in cleaned7] == [1, 1, 2, 2, 3, 3, 4, 4, 5, 5]


def test_offline_single_page_rescan_local(tmp_path: Path):
    import cv2
    import numpy as np

    raw_dir = tmp_path / "pages_raw"
    raw_dir.mkdir(parents=True)
    p1_img = raw_dir / "page_001.png"
    blank = np.full((1000, 800, 3), 255, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", blank)
    assert ok
    p1_img.write_bytes(buf.tobytes())

    roster = {
        "revision": 1,
        "metadata": {"score_mode": "transposing", "uses_key_signatures": True},
        "tracks": [{"track_id": "P01", "name": "Piano", "members": ["Piano"], "max_staves": 2}],
        "pages": [
            {
                "page_no": 1,
                "excluded": False,
                "raw_image": str(p1_img),
                "geom_meta": {"ref_x0": 100.0, "ref_x1": 700.0, "med_sp": 10.0},
                "needs_human_check": True,
                "warnings": ["旧警告"],
                "conflict_issues": [{"kind": "count_mismatch", "message": "旧冲突"}],
                "resolved_staves": [
                    {"staff_id": 1, "system_idx": 1, "y0": 100.0, "y1": 140.0, "x0": 100.0, "x1": 700.0, "sp": 10.0, "staff_type": "5-line", "status": "ok"},
                    {"staff_id": 2, "system_idx": 1, "y0": 240.0, "y1": 280.0, "x0": 100.0, "x1": 700.0, "sp": 10.0, "staff_type": "5-line", "status": "ok"},
                    {"staff_id": 3, "system_idx": 1, "y0": 480.0, "y1": 520.0, "x0": 100.0, "x1": 700.0, "sp": 10.0, "staff_type": "5-line", "status": "ok"},
                    {"staff_id": 4, "system_idx": 1, "y0": 620.0, "y1": 660.0, "x0": 100.0, "x1": 700.0, "sp": 10.0, "staff_type": "5-line", "status": "ok"},
                ],
            }
        ],
        "metrics": {"api_calls": 0, "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}},
        "correction_history": [],
    }
    res = rescan_single_page_local(roster, tmp_path, 1)
    assert res["local_only_action"] is True
    assert res["conflict_count"] == 0
    assert roster["metrics"]["api_calls"] == 0
    st = roster["pages"][0]["resolved_staves"]
    assert [s["system_idx"] for s in st] == [1, 1, 2, 2]
    assert all(s["canonical_instrument"] == "Piano" for s in st)
    assert roster["pages"][0]["user_verified"] is True


def test_local_reader_grand_staff_ties_clefs_and_copista_ts(tmp_path: Path):
    job = _make_job(n_staves=2, time_sigs=[])
    u4a = {
        "unit_key": job.unit_key,
        "tier": "dense",
        "staves_matched": [
            {
                "staff_local_idx": 1,
                "detected_time_sigs": [{"global_m": 1, "value": "3/4"}],
                "clef_events": [
                    {"global_m": 2, "staff": 1, "clef": "F4", "is_bar_start": False, "before_anchor_id": 3}
                ],
            }
        ],
        "measures": [
            {
                "global_m": 1,
                "anchors": [
                    {"anchor_id": 1, "kind": "note", "staff": 1, "voice": 1, "pitch_draft": "G4", "type_draft": "half", "dots": 1, "ties_draft": ["start"]},
                    {"anchor_id": 2, "kind": "note", "staff": 2, "voice": 5, "pitch_draft": "C3", "type_draft": "half", "dots": 1},
                ],
            },
            {
                "global_m": 2,
                "anchors": [
                    {"anchor_id": 3, "kind": "note", "staff": 1, "voice": 1, "pitch_draft": "G4", "type_draft": "half", "dots": 1},
                ],
            },
        ],
    }

    doc, stats = run_step4b_local(tmp_path, [job], {"units": [u4a]})
    assert stats["api_calls"] == 0
    assert stats["total_tokens"] == 0
    ms = doc["units"][0]["measures"]
    assert len(ms) == 2
    assert ms[0]["time_sig"] == "3/4"
    # Cross-bar tie paired cleanly: bar 1 G4 start -> bar 2 G4 stop
    v1_m1 = [v for v in ms[0]["voices"] if v["voice"] == 1][0]
    v1_m2 = [v for v in ms[1]["voices"] if v["voice"] == 1][0]
    assert v1_m1["events"][0]["tie"] == "start"
    assert v1_m2["events"][0]["tie"] == "stop"
    # Silent staff 2 in bar 2 padded with measure_rest
    st2_m2 = [v for v in ms[1]["voices"] if v["default_staff"] == 2]
    assert st2_m2 and st2_m2[0]["events"][0]["kind"] == "measure_rest"
    # Mid-bar clef change preserved
    assert ms[1]["attributes_changes"] and ms[1]["attributes_changes"][0]["clef"] == "F4"


def test_local_reader_1line_unpitched_percussion():
    job = _make_job(n_staves=1, is_unpitched=True, time_sigs=[{"bar_in_system": 1, "value": "4/4"}])
    u4a = {
        "unit_key": job.unit_key,
        "measures": [
            {
                "global_m": 1,
                "anchors": [
                    {"anchor_id": 1, "kind": "note", "staff": 1, "voice": 1, "type_draft": "whole"},
                ],
            },
            {"global_m": 2, "anchors": []},
        ],
    }
    ms, ts = _convert_unit_anchors_to_measures(job, u4a)
    assert ts == "4/4"
    assert ms[0]["voices"][0]["events"][0]["unpitched"] is True
    assert ms[1]["voices"][0]["events"][0]["kind"] == "measure_rest"
