"""Unit tests for Step 4 dual-slot API config and VLM-first vs balanced trust weighting."""

from __future__ import annotations

import tempfile
from pathlib import Path

from app import llm_config
from app.step4_omr.pipeline import _inject_detected_clefs_into_measures, _merge_same_system_track_units
from app.step4_omr.schema import StaffPrior, Step4UnitJob
from app.step4_omr.vlm_reader import _build_window_prompt, merge_strip_and_single_bar_measure


def _dummy_job(ukey: str, gm_start: int, gm_end: int) -> Step4UnitJob:
    staves = [
        StaffPrior(staff_local_idx=1, staff_id=1, y0=20, y1=60, x0=0, x1=400, sp=10, clef="G2", key_fifths=0),
        StaffPrior(staff_local_idx=2, staff_id=2, y0=90, y1=130, x0=0, x1=400, sp=10, clef="F4", key_fifths=0),
    ]
    return Step4UnitJob(
        unit_key=ukey,
        layout_run_id="run_test",
        source_roster_revision=1,
        page_no=1,
        system_idx=1,
        unit_idx=1,
        unit_kind="grand",
        staff_type="5-line",
        is_grand=True,
        is_unpitched=False,
        all_rest=False,
        label_zh="钢琴",
        canonical_instrument="piano",
        players=["p1"],
        track_ids=["P01"],
        transposition_segments=[],
        staves=staves,
        clean_path=Path("c.png"),
        ghost_path=Path("g.png"),
        clean_bbox_px=[0, 0, 400, 150],
        ghost_bbox_px=[0, 0, 400, 150],
        roi_bbox_px=[0, 0, 400, 150],
        barline_xs=[0.0, 200.0, 400.0],
        measure_boxes=[[0.0, 200.0], [200.0, 400.0]],
        global_m_start=gm_start,
        global_m_end=gm_end,
        windows=[],
        time_signatures_prior=[{"bar_in_system": 1, "value": "4/4"}],
        concert_key_fifths_prior=[{"bar_in_system": 1, "value": 0}],
        tempos_prior=[],
        rehearsal_marks_prior=[],
        inline_changes=[],
        doubts=[],
        barline_trust="normal",
        unit_trust="normal",
        system_confidence="exact",
        metadata={},
    )


def test_dual_slot_config_resolution_and_save() -> None:
    orig_path = llm_config.CONFIG_PATH
    try:
        with tempfile.TemporaryDirectory() as td:
            llm_config.CONFIG_PATH = Path(td) / "llm_config.json"
            saved = llm_config.save_config({
                "preset": "gemini",
                "vision_model": "models/gemini-4-neon",
                "step4_dense_model": "models/gemini-4-neon",
                "step4_dense_thinking": True,
                "step4_dense_trust_mode": "vlm_first",
                "step4_simple_model": "models/gemini-3.8-flash",
                "step4_simple_thinking": False,
                "step4_simple_trust_mode": "balanced",
                "step4_density_routing_enabled": False,
            })
            dense = llm_config.resolved_step4_slot(saved, "dense")
            simple = llm_config.resolved_step4_slot(saved, "simple")
            assert dense["model"] == "models/gemini-4-neon"
            assert dense["enable_thinking"] is True
            assert dense["trust_mode"] == "vlm_first"
            assert simple["model"] == "models/gemini-3.8-flash"
            assert simple["enable_thinking"] is False
            assert simple["trust_mode"] == "balanced"
            assert dense["density_routing_enabled"] is False

            # Empty dense/simple slots fall back to vision_model cleanly
            fallback_cfg = dict(llm_config.DEFAULT_CONFIG)
            fallback_cfg["vision_model"] = "models/gemini-4-neon"
            assert llm_config.resolved_step4_slot(fallback_cfg, "dense")["model"] == "models/gemini-4-neon"
            assert llm_config.resolved_step4_slot(fallback_cfg, "simple")["model"] == "models/gemini-4-neon"
    finally:
        llm_config.CONFIG_PATH = orig_path


def test_clef_reconciliation_vlm_first_vs_balanced() -> None:
    job1 = _dummy_job("p001_s01_u01", 1, 2)
    job2 = _dummy_job("p001_s02_u02", 3, 4)

    # 4a wrongly says M1 staff 2 is F4 and M2 mid-bar is C3; VLM explicitly says M1 staff 2 is G2 and M2 mid-bar is F4!
    # Also on M3 (new system), VLM omitted bar-start clef because of local entry_state, while 4a saw G2 -> 4a should still fill M3!
    s4a_by_unit = {
        "p001_s01_u01": {
            "staves_matched": [
                {"staff_local_idx": 1, "detected_clef": "G2", "clef_events": [{"global_m": 1, "staff": 1, "clef": "G2", "is_bar_start": True}]},
                {
                    "staff_local_idx": 2,
                    "detected_clef": "F4",
                    "clef_events": [
                        {"global_m": 1, "staff": 2, "clef": "F4", "is_bar_start": True},
                        {"global_m": 2, "staff": 2, "clef": "C3", "is_bar_start": False, "before_anchor_id": 10},
                    ],
                },
            ]
        },
        "p001_s02_u02": {
            "staves_matched": [
                {"staff_local_idx": 1, "detected_clef": "G2", "clef_events": []},
                {"staff_local_idx": 2, "detected_clef": "G2", "clef_events": [{"global_m": 3, "staff": 2, "clef": "G2", "is_bar_start": True}]},
            ]
        },
    }

    u1_doc = {
        "unit_key": "p001_s01_u01",
        "measures": [
            {
                "global_m": 1,
                "attributes_changes": [{"at_event_idx": 0, "staff": 2, "clef": "G2"}],
                "voices": [{"voice": 5, "default_staff": 2, "events": [{"kind": "note", "pitch": "E4", "type": "whole", "anchor_ref": 1}]}],
            },
            {
                "global_m": 2,
                "attributes_changes": [],
                "voices": [
                    {
                        "voice": 5,
                        "default_staff": 2,
                        "events": [
                            {"kind": "note", "pitch": "E4", "type": "half", "anchor_ref": 9},
                            {"kind": "note", "pitch": "E2", "type": "half", "anchor_ref": 10, "clef_before": "F4"},
                        ],
                    }
                ],
            },
        ],
    }
    u2_doc = {
        "unit_key": "p001_s02_u02",
        "measures": [
            {
                "global_m": 3,
                "attributes_changes": [],
                "voices": [{"voice": 5, "default_staff": 2, "events": [{"kind": "note", "pitch": "E4", "type": "whole"}]}],
            },
        ],
    }

    # 1. Strong model tier (vlm_first): VLM M1 G2 wins, VLM M2 mid-bar F4 is NOT overwritten by 4a C3, and 4a still fills M3 G2!
    init_vf, ms_vf = _inject_detected_clefs_into_measures([(job1, u1_doc), (job2, u2_doc)], s4a_by_unit, trust_mode="vlm_first")
    assert init_vf[1]["clef"] == "G2", init_vf
    assert ms_vf[1]["voices"][0]["events"][1]["clef_before"] == "F4"
    m3_clefs = [a["clef"] for a in ms_vf[2]["attributes_changes"] if a.get("staff") == 2 and a.get("clef")]
    assert m3_clefs == ["G2"], m3_clefs

    # 2. Balanced tier (lightweight model): 4a M1 F4 keeps priority over weak VLM
    init_bal, ms_bal = _inject_detected_clefs_into_measures([(job1, u1_doc), (job2, u2_doc)], s4a_by_unit, trust_mode="balanced")
    assert init_bal[1]["clef"] == "F4", init_bal


def test_window_prompt_reflects_trust_mode() -> None:
    from dataclasses import replace

    job = _dummy_job("p001_s01_u01", 1, 2)
    win = {"measures_in_window": [{"global_m": 1, "bar_in_system": 1}]}
    p_vf = _build_window_prompt(job, win, {1: []}, {}, dual_image=True, trust_mode="vlm_first")
    p_bal = _build_window_prompt(job, win, {1: []}, {}, dual_image=True, trust_mode="balanced")
    assert "HIGH MODEL WEIGHT" in p_vf
    assert "HIGH MODEL WEIGHT" not in p_bal
    assert "VOCAL/LYRICS TRACK" not in p_vf

    vocal_job = replace(job, canonical_instrument="soprano", label_zh="女高音", is_grand=False)
    p_voc = _build_window_prompt(vocal_job, win, {1: []}, {}, dual_image=True, trust_mode="vlm_first")
    assert "VOCAL/LYRICS TRACK" in p_voc


def test_merge_same_system_3staff_split() -> None:
    from dataclasses import replace

    j_top = _dummy_job("p009_s03_u03", 126, 127)
    j_bot = replace(
        _dummy_job("p009_s03_u04", 126, 127),
        unit_idx=4,
        unit_kind="divisi_single",
        is_grand=False,
        staves=[StaffPrior(staff_local_idx=1, staff_id=7, y0=160, y1=200, x0=0, x1=400, sp=10, clef="F4", key_fifths=0)],
    )
    u_top = {
        "unit_key": "p009_s03_u03",
        "measures": [
            {"global_m": 126, "voices": [{"voice": 1, "default_staff": 1, "events": [{"kind": "note", "pitch": "C5", "type": "whole", "staff": 1}]}]},
        ],
    }
    u_bot = {
        "unit_key": "p009_s03_u04",
        "measures": [
            {"global_m": 126, "voices": [{"voice": 1, "default_staff": 1, "events": [{"kind": "note", "pitch": "C2", "type": "whole", "staff": 1}]}]},
        ],
    }
    merged, _, max_st = _merge_same_system_track_units([(j_top, u_top), (j_bot, u_bot)], {})
    assert len(merged) == 1 and max_st == 3
    m126 = merged[0][1]["measures"][0]
    assert len(m126["voices"]) == 2
    assert m126["voices"][1]["default_staff"] == 3 and m126["voices"][1]["voice"] == 9
    assert m126["voices"][1]["events"][0]["staff"] == 3


def test_quality_presets_eco_high_max_resolution() -> None:
    cfg = dict(llm_config.DEFAULT_CONFIG)
    cfg["step4_dense_model"] = "models/gemini-4-neon"
    cfg["step4_simple_model"] = "models/gemini-3.8-flash"

    p_max = llm_config.resolved_step4_preset(cfg, "max")
    assert p_max["density_routing"] is False and p_max["max_two_pass"] is True
    assert p_max["dense_slot"]["model"] == "models/gemini-4-neon"
    assert p_max["simple_slot"]["model"] == "models/gemini-4-neon"
    assert p_max["dense_1staff_effort"] == "medium" and p_max["ghost_max_rounds"] == 3

    p_high = llm_config.resolved_step4_preset(cfg, "high")
    assert p_high["density_routing"] is True and p_high["eco_local_fastpath"] is False
    assert p_high["dense_slot"]["model"] == "models/gemini-4-neon"
    assert p_high["simple_slot"]["model"] == "models/gemini-3.8-flash"
    assert p_high["simple_slot"]["enable_thinking"] is False
    assert p_high["dense_1staff_effort"] == "low" and p_high["dense_multistaff_effort"] == "medium"
    assert p_high["ghost_max_rounds"] == 1 and p_high["ghost_hard_errors_only"] is False

    p_low = llm_config.resolved_step4_preset(cfg, "low")
    assert p_low["preset"] == "low"
    assert p_low["density_routing"] is True and p_low["eco_local_fastpath"] is True
    assert p_low["all_fast_model"] is True and p_low["dual_image"] is False
    assert p_low["dense_slot"]["model"] == "models/gemini-3.8-flash"
    assert p_low["simple_slot"]["model"] == "models/gemini-3.8-flash"
    assert p_low["dense_slot"]["enable_thinking"] is False
    assert p_low["ghost_max_rounds"] == 0
    assert p_low["ghost_bar_only"] is True
    assert p_low["ghost_hard_errors_only"] is True
    assert llm_config.resolved_step4_preset(cfg, "eco")["preset"] == "low"


def test_max_two_pass_crossbar_and_singlebar_fusion() -> None:
    # Pass 1 (whole-strip): has entering cross-bar slur stop + leaving cross-bar slur start + repeat barline + octave_shift start,
    # but misread beat-2 accidental (F4 instead of F#4).
    strip_m = {
        "global_m": 5,
        "bar_in_system": 2,
        "time_sig": "4/4",
        "right_barline": {"bar_style": "light-heavy", "repeat": "backward"},
        "header_directions": [{"type": "words", "text": "dolce"}],
        "voices": [
            {
                "voice": 1,
                "default_staff": 1,
                "events": [
                    {
                        "kind": "note", "pitch": "E5", "type": "half",
                        "slurs": [{"type": "stop", "number": 1}],
                        "directions_before": [{"type": "octave_shift", "shift_type": "down", "size": 8}],
                    },
                    {
                        "kind": "note", "pitch": "F4", "type": "half",
                        "slurs": [{"type": "start", "number": 2}],
                    },
                ],
            }
        ],
    }
    # Pass 2 (4x single-bar zoom): nailed F#4 + staccato, but couldn't see cross-bar slur edges or repeat barline
    single_m = {
        "global_m": 5,
        "bar_in_system": 2,
        "time_sig": "4/4",
        "right_barline": "regular",
        "header_directions": [],
        "voices": [
            {
                "voice": 1,
                "default_staff": 1,
                "events": [
                    {"kind": "note", "pitch": "E5", "type": "half"},
                    {"kind": "note", "pitch": "F#4", "type": "half", "accidental": "sharp", "articulations": ["staccato"]},
                ],
            }
        ],
    }
    fused = merge_strip_and_single_bar_measure(strip_m, single_m, "4/4")
    evs = fused["voices"][0]["events"]
    # Intra-bar micro-details from Pass 2 single-bar:
    assert evs[1]["pitch"] == "F#4" and evs[1]["articulations"] == ["staccato"]
    # Cross-bar continuity from Pass 1 whole-strip:
    assert fused["right_barline"]["repeat"] == "backward"
    assert fused["header_directions"][0]["text"] == "dolce"
    assert evs[0]["slurs"] == [{"type": "stop", "number": 1}]
    assert evs[1]["slurs"] == [{"type": "start", "number": 2}]
    assert evs[0]["directions_before"][0]["type"] == "octave_shift"
    # Pitch disagreement flagged for 4c Ghost arbitration:
    assert isinstance(fused.get("_max_pass_disagreement"), dict)
    assert fused["_max_pass_disagreement"]["chosen"] == "single_bar"

    # Guard: if Pass 2 breaks beat conservation (3 beats in 4/4), keep beat-exact Pass 1!
    broken_single = {
        "global_m": 5,
        "time_sig": "4/4",
        "voices": [{"voice": 1, "default_staff": 1, "events": [{"kind": "note", "pitch": "E5", "type": "half"}, {"kind": "note", "pitch": "F#4", "type": "quarter"}]}],
    }
    guarded = merge_strip_and_single_bar_measure(strip_m, broken_single, "4/4")
    assert guarded["voices"][0]["events"][1]["pitch"] == "F4"
    assert guarded["_max_pass_disagreement"]["chosen"] == "whole_strip"


if __name__ == "__main__":
    test_dual_slot_config_resolution_and_save()
    test_clef_reconciliation_vlm_first_vs_balanced()
    test_window_prompt_reflects_trust_mode()
    test_merge_same_system_3staff_split()
    test_quality_presets_eco_high_max_resolution()
    test_max_two_pass_crossbar_and_singlebar_fusion()
    print("ALL_TRUST_AND_ROUTING_TESTS_PASSED")
