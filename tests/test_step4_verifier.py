"""Unit tests for Step 4c deterministic verifier and span balancer."""

from __future__ import annotations

from app.step4_omr.verifier import (
    audit_repeat_and_ending_structure,
    verify_and_balance_track_spans,
    verify_measure,
)


def test_beat_conservation_and_missed_barline_detection() -> None:
    # Exact 2/4 bar
    m_ok = {
        "global_m": 2,
        "time_sig": "2/4",
        "voices": [
            {
                "voice": 1,
                "default_staff": 1,
                "events": [
                    {"kind": "note", "pitch": "A4", "type": "eighth"},
                    {"kind": "rest", "type": "16th"},
                    {"kind": "note", "pitch": "A4", "type": "16th"},
                    {"kind": "note", "pitch": "A4", "type": "16th"},
                    {"kind": "note", "pitch": "C5", "type": "16th"},
                    {"kind": "note", "pitch": "B4", "type": "16th"},
                    {"kind": "note", "pitch": "A4", "type": "16th"},
                ],
            }
        ],
    }
    v_ok = verify_measure(m_ok, active_ts_str="2/4", n_staves=1, is_unpitched=False, barline_trust="normal", unit_trust="normal")
    assert v_ok["hard_errors"] == 0, v_ok

    # Underfull 2/4 bar (missing 16th)
    m_under = {
        "global_m": 3,
        "time_sig": "2/4",
        "voices": [
            {
                "voice": 1,
                "default_staff": 1,
                "events": [
                    {"kind": "note", "pitch": "A4", "type": "quarter"},
                    {"kind": "note", "pitch": "B4", "type": "eighth"},
                    {"kind": "note", "pitch": "C5", "type": "16th"},
                ],
            }
        ],
    }
    v_under = verify_measure(m_under, active_ts_str="2/4", n_staves=1, is_unpitched=False, barline_trust="normal", unit_trust="normal")
    assert v_under["hard_errors"] == 1
    assert v_under["issues"][0]["code"] == "beat_underfull"

    # Double duration -> suspected missed barline
    m_2x = {
        "global_m": 4,
        "time_sig": "2/4",
        "voices": [
            {
                "voice": 1,
                "default_staff": 1,
                "events": [
                    {"kind": "note", "pitch": "A4", "type": "half"},
                    {"kind": "note", "pitch": "E5", "type": "half"},
                ],
            }
        ],
    }
    v_2x = verify_measure(m_2x, active_ts_str="2/4", n_staves=1, is_unpitched=False, barline_trust="weak", unit_trust="normal")
    assert v_2x["issues"][0]["code"] == "suspected_missed_barline"


def test_span_balancing_drops_orphan_slurs_at_barriers_and_closes_wedges() -> None:
    measures = [
        {
            "global_m": 12,
            "right_barline": {"bar_style": "light-heavy", "repeat": "backward"},
            "voices": [
                {
                    "voice": 1,
                    "events": [
                        {
                            "kind": "note", "pitch": "A4", "type": "quarter",
                            "slurs": [{"type": "stop", "number": 1}, {"type": "start", "number": 1}],
                            "directions_before": [{"type": "wedge", "wedge_type": "crescendo", "number": 1}],
                        },
                        {"kind": "rest", "type": "quarter"},
                    ],
                }
            ],
        },
        {
            "global_m": 13,
            "voices": [
                {
                    "voice": 1,
                    "events": [
                        {"kind": "note", "pitch": "E6", "type": "quarter", "slurs": [{"type": "start", "number": 1}]},
                        {"kind": "note", "pitch": "C6", "type": "quarter", "slurs": [{"type": "stop", "number": 1}]},
                    ],
                }
            ],
        },
    ]
    ws = verify_and_balance_track_spans(measures)
    codes = {w["code"] for w in ws}
    assert "dropped_orphan_slur_stop" in codes
    assert "dropped_orphan_slur_start_bar_end_barrier" in codes
    assert "closed_trailing_open_wedge" in codes
    # M12's orphan start MUST be gone, and M13's own slur MUST stay intact as number 1!
    assert measures[0]["voices"][0]["events"][0]["slurs"] == []
    assert measures[1]["voices"][0]["events"][0]["slurs"] == [{"type": "start", "number": 1}]
    assert measures[1]["voices"][0]["events"][1]["slurs"] == [{"type": "stop", "number": 1}]


def test_multistaff_m1_partial_underfull_is_not_pickup() -> None:
    m1 = {
        "global_m": 1,
        "time_sig": "4/4",
        "voices": [
            {"voice": 1, "default_staff": 1, "events": [{"kind": "note", "pitch": "D#5", "type": "half"}, {"kind": "note", "pitch": "G#5", "type": "quarter"}]},
            {"voice": 5, "default_staff": 2, "events": [{"kind": "note", "pitch": "E4", "type": "whole"}]},
        ],
    }
    v = verify_measure(m1, active_ts_str="4/4", n_staves=2, is_unpitched=False, barline_trust="normal", unit_trust="normal", is_first_measure_of_piece=True)
    assert v["hard_errors"] == 1
    assert v["issues"][0]["code"] == "beat_underfull"


def test_per_voice_slur_isolation_and_overlong_slur_drop() -> None:
    # 1. Voice 5 orphan stop MUST NOT hijack Voice 1's slur start
    # 2. A slur spanning 12 bars (>10) MUST have BOTH start and stop deleted
    measures = []
    for gm in range(1, 13):
        v1_evs = [{"kind": "note", "pitch": "E5", "type": "whole"}]
        v5_evs = [{"kind": "note", "pitch": "E3", "type": "whole"}]
        if gm == 1:
            v1_evs[0]["slurs"] = [{"type": "start", "number": 1}]
            v5_evs[0]["slurs"] = [{"type": "stop", "number": 1}]  # orphan in v5
        elif gm == 12:
            v1_evs[0]["slurs"] = [{"type": "stop", "number": 1}]  # 12 bars long -> must drop!
        measures.append({
            "global_m": gm,
            "voices": [
                {"voice": 1, "default_staff": 1, "events": v1_evs},
                {"voice": 5, "default_staff": 2, "events": v5_evs},
            ],
        })
    ws = verify_and_balance_track_spans(measures, max_slur_bars=10)
    codes = {w["code"] for w in ws}
    assert "dropped_orphan_slur_stop" in codes
    assert "dropped_overlong_slur" in codes
    assert measures[0]["voices"][0]["events"][0]["slurs"] == []
    assert measures[0]["voices"][1]["events"][0]["slurs"] == []
    assert measures[11]["voices"][0]["events"][0]["slurs"] == []


def test_readonly_repeat_and_ending_audit() -> None:
    # Valid repeat + 1st/2nd ending -> 0 warnings
    ms_ok = [
        {"global_m": 1, "left_barline": {"bar_style": "heavy-light", "repeat": "forward"}},
        {"global_m": 2, "left_barline": {"ending": {"number": "1", "type": "start"}}, "right_barline": {"bar_style": "light-heavy", "repeat": "backward", "ending": {"number": "1", "type": "stop"}}},
        {"global_m": 3, "left_barline": {"ending": {"number": "2", "type": "start"}}, "right_barline": {"ending": {"number": "2", "type": "discontinue"}}},
    ]
    assert audit_repeat_and_ending_structure(ms_ok) == []

    # Broken: forward repeat unclosed, 1st ending missing backward repeat & missing 2nd ending
    ms_bad = [
        {"global_m": 1, "left_barline": {"bar_style": "heavy-light", "repeat": "forward"}},
        {"global_m": 2, "left_barline": {"ending": {"number": "1", "type": "start"}}, "right_barline": {"ending": {"number": "1", "type": "stop"}}},
    ]
    codes = {w["code"] for w in audit_repeat_and_ending_structure(ms_bad)}
    assert "repeat_forward_without_backward" in codes
    assert "first_ending_without_backward_repeat" in codes
    assert "ending_numbers_incomplete" in codes


if __name__ == "__main__":
    test_beat_conservation_and_missed_barline_detection()
    test_span_balancing_drops_orphan_slurs_at_barriers_and_closes_wedges()
    test_multistaff_m1_partial_underfull_is_not_pickup()
    test_per_voice_slur_isolation_and_overlong_slur_drop()
    test_readonly_repeat_and_ending_audit()
    print("ALL_VERIFIER_TESTS_PASSED")
