"""Unit tests for Step 4a 1-line percussion anchor extraction and per-measure density telemetry."""

from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw

from app.step4_omr.copista_draft import (
    DENSITY_VERSION,
    WINDOW_PLAN_VERSION,
    _aggregate_window_density,
    _collect_det_symbol_counts,
    _compute_measure_density_metrics,
    _extract_1line_percussion_anchors,
    _plan_density_windows,
    classify_unit_density_tier,
)
from app.step4_omr.schema import StaffPrior, Step4UnitJob


def _make_dummy_job(
    *,
    is_unpitched: bool = False,
    is_grand: bool = False,
    n_staves: int = 1,
    all_rest: bool = False,
    doubts: list | None = None,
) -> Step4UnitJob:
    staves = [
        StaffPrior(
            staff_local_idx=i + 1,
            staff_id=i + 1,
            y0=40.0 + i * 70.0,
            y1=80.0 + i * 70.0,
            x0=0.0,
            x1=600.0,
            sp=10.0,
            staff_type="1-line" if is_unpitched else "5-line",
            clef="perc" if is_unpitched else ("F4" if i == 1 else "G2"),
            key_fifths=0,
        )
        for i in range(n_staves)
    ]
    return Step4UnitJob(
        unit_key="p001_s01_u01",
        layout_run_id="test_run",
        source_roster_revision=1,
        page_no=1,
        system_idx=1,
        unit_idx=1,
        unit_kind="grand" if is_grand else "single",
        staff_type="1-line" if is_unpitched else "5-line",
        is_grand=is_grand,
        is_unpitched=is_unpitched,
        all_rest=all_rest,
        label_zh="测试",
        canonical_instrument="percussion" if is_unpitched else "piano",
        players=["p1"],
        track_ids=["t1"],
        transposition_segments=[],
        staves=staves,
        clean_path=Path("dummy.png"),
        ghost_path=Path("dummy_g.png"),
        clean_bbox_px=[0, 0, 600, 120 + (n_staves - 1) * 70],
        ghost_bbox_px=[0, 0, 600, 120 + (n_staves - 1) * 70],
        roi_bbox_px=[0, 0, 600, 120 + (n_staves - 1) * 70],
        barline_xs=[0.0, 200.0, 400.0, 600.0],
        measure_boxes=[[0.0, 200.0], [200.0, 400.0], [400.0, 600.0]],
        global_m_start=1,
        global_m_end=3,
        windows=[],
        time_signatures_prior=["4/4"],
        concert_key_fifths_prior=[0],
        tempos_prior=[],
        rehearsal_marks_prior=[],
        inline_changes=[],
        doubts=doubts or [],
        barline_trust="normal",
        unit_trust="normal",
        system_confidence="exact",
        metadata={},
    )


def test_1line_percussion_preserves_subdivisions_and_attrs() -> None:
    job = _make_dummy_job(is_unpitched=True)
    dets = [
        {"cls": "note_eighth", "conf": 0.9, "xyxy": [40, 50, 52, 62], "attrs": {"dots": "1", "stem": "down", "grace": "none"}},
        {"cls": "note_16th", "conf": 0.85, "xyxy": [80, 50, 92, 62], "attrs": {"dots": "<na>", "stem": "down", "grace": "acc"}},
        {"cls": "note_32nd", "conf": 0.8, "xyxy": [120, 50, 132, 62]},
        {"cls": "rest_16th", "conf": 0.9, "xyxy": [150, 50, 160, 62]},
        {"cls": "mRest_measure", "conf": 0.92, "xyxy": [280, 50, 310, 62]},
    ]
    staves, ancs = _extract_1line_percussion_anchors(job, dets, scale=1.0, pad_x=0, pad_y=0)
    assert staves[0]["detected_clef"] == "perc"
    assert [a["type_draft"] for a in ancs] == ["eighth", "16th", "32nd", "16th", "whole"]
    assert ancs[0]["dots"] == 1 and ancs[0]["stem"] == "down" and not ancs[0]["grace"]
    assert ancs[1]["grace"] is True
    assert ancs[4]["kind"] == "rest" and ancs[4]["global_m"] == 2


def test_density_metrics_separate_empty_simple_and_dense_bars() -> None:
    job = _make_dummy_job(
        is_grand=True,
        n_staves=2,
        doubts=[{"bbox_px": [420, 10, 460, 35]}],
    )
    staves_matched = [
        {"staff_local_idx": 1, "y0_clean": 40.0, "y1_clean": 80.0, "sp": 10.0, "clef_events": [{"global_m": 3, "is_bar_start": False, "clef": "F4"}]},
        {"staff_local_idx": 2, "y0_clean": 110.0, "y1_clean": 150.0, "sp": 10.0, "clef_events": []},
    ]
    # M1: empty rest bar; M2: simple quarter melody; M3: dense chords + 32nd notes + marks + mid-bar clef
    anchors_by_m = {
        1: [{"kind": "rest", "type_draft": "whole", "voice": 1, "staff": 1, "conf": 0.95}],
        2: [
            {"kind": "note", "type_draft": "quarter", "voice": 1, "staff": 1, "chord": False, "grace": False, "conf": 0.96},
            {"kind": "note", "type_draft": "quarter", "voice": 1, "staff": 1, "chord": False, "grace": False, "conf": 0.95},
            {"kind": "note", "type_draft": "half", "voice": 1, "staff": 1, "chord": False, "grace": False, "conf": 0.97},
        ],
        3: [
            {"kind": "note", "type_draft": "32nd", "voice": 1, "staff": 1, "chord": False, "grace": False, "accidental_draft": "sharp", "conf": 0.60},
            {"kind": "note", "type_draft": "32nd", "voice": 1, "staff": 1, "chord": True, "grace": False, "conf": 0.65},
            {"kind": "note", "type_draft": "32nd", "voice": 1, "staff": 1, "chord": False, "grace": False, "conf": 0.85},
            {"kind": "note", "type_draft": "16th", "voice": 5, "staff": 2, "chord": False, "grace": False, "conf": 0.88},
            {"kind": "note", "type_draft": "16th", "voice": 5, "staff": 2, "chord": True, "grace": False, "conf": 0.88},
        ],
    }
    dets = [
        {"cls": "mRest", "conf": 0.9, "xyxy": [90, 55, 110, 65]},
        {"cls": "accid_ks", "conf": 0.95, "xyxy": [210, 50, 220, 65]},  # key sig ignored
        {"cls": "accid_sharp", "conf": 0.85, "xyxy": [430, 50, 440, 65]},
        {"cls": "artic_stacc", "conf": 0.8, "xyxy": [450, 30, 456, 36]},
        {"cls": "dynam_pp", "conf": 0.9, "xyxy": [460, 90, 480, 102]},
        {"cls": "curve", "conf": 0.75, "xyxy": [440, 25, 510, 35]},
    ]
    det_counts = _collect_det_symbol_counts(job, dets, scale=1.0, pad_x=0)
    assert det_counts.get(2, {}).get("det_accid_count", 0) == 0
    assert det_counts[3]["det_accid_count"] == 1
    assert det_counts[3]["det_artic_count"] == 1
    assert det_counts[3]["det_expr_count"] == 1
    assert det_counts[3]["det_curve_count"] == 1

    im = Image.new("L", (600, 190), 255)
    dr = ImageDraw.Draw(im)
    # Paint dark corridor marks in M3 above staff 1
    dr.rectangle([420, 5, 560, 30], fill=0)

    dm = _compute_measure_density_metrics(job, staves_matched, anchors_by_m, det_counts, im)
    assert dm[1]["density_version"] == DENSITY_VERSION
    assert dm[1]["is_empty_or_rest_est"] is True
    assert dm[2]["is_empty_or_rest_est"] is False and dm[2]["chord_note_count"] == 0 and dm[2]["sub16_count"] == 0
    assert dm[3]["chord_note_count"] == 2 and dm[3]["sub32_count"] == 3 and dm[3]["sub16_count"] == 5
    assert dm[3]["voice_count"] == 2 and dm[3]["mid_bar_clef_count"] == 1
    assert dm[3]["step3_doubt_count"] == 1 and dm[3]["low_conf_note_count"] == 2
    assert dm[3]["ink_ratio_corridor"] > dm[2]["ink_ratio_corridor"]
    assert dm[3]["total_extra_marks"] == 5  # accid + artic + expr + curve + mid_bar_clef

    win_sum = _aggregate_window_density([{"global_m": 2}, {"global_m": 3}], dm)
    assert win_sum["note_count"] == 8 and win_sum["chord_note_count"] == 2 and win_sum["all_empty_or_rest"] is False


def test_3tier_router_and_whole_strip_window_planning() -> None:
    # 1. Skip tier: 0 notes + low corridor ink
    job_s = _make_dummy_job(is_grand=False, n_staves=1)
    dm_skip = {
        1: {"note_count": 0, "sub16_count": 0, "sub32_count": 0, "anchor_accid_count": 0, "det_accid_count": 0, "total_extra_marks": 0, "ink_ratio_corridor": 0.008},
        2: {"note_count": 0, "sub16_count": 0, "sub32_count": 0, "anchor_accid_count": 0, "det_accid_count": 0, "total_extra_marks": 0, "ink_ratio_corridor": 0.012},
    }
    tier, _ = classify_unit_density_tier(job_s, dm_skip)
    assert tier == "skip"

    # 2. Simple tier: 1-staff orchestral part with <=12 notes/bar, 0 32nd, <=4 16th, <=3 accid, <=10 marks
    dm_simple = {
        1: {"note_count": 6, "sub16_count": 2, "sub32_count": 0, "anchor_accid_count": 1, "det_accid_count": 1, "total_extra_marks": 5, "ink_ratio_corridor": 0.04},
        2: {"note_count": 8, "sub16_count": 0, "sub32_count": 0, "anchor_accid_count": 2, "det_accid_count": 2, "total_extra_marks": 7, "ink_ratio_corridor": 0.05},
    }
    tier, _ = classify_unit_density_tier(job_s, dm_simple)
    assert tier == "simple"

    # 3. Dense tier triggers: grand staff OR sub32 > 0 OR max_n > 12 OR max_acc > 3
    job_g = _make_dummy_job(is_grand=True, n_staves=2)
    assert classify_unit_density_tier(job_g, dm_simple)[0] == "dense"
    dm_s32 = {1: {**dm_simple[1], "sub32_count": 2}}
    assert classify_unit_density_tier(job_s, dm_s32)[0] == "dense"
    dm_many = {1: {**dm_simple[1], "note_count": 15}}
    assert classify_unit_density_tier(job_s, dm_many)[0] == "dense"

    # 4. Whole-Strip-First window planning: <=65 notes & good zoom -> single whole-strip window!
    ancs_normal = {1: [{"kind": "note"}] * 10, 2: [{"kind": "note"}] * 12, 3: [{"kind": "note"}] * 8}
    assert _plan_density_windows(job_g, ancs_normal) == [(0, 2)]

    # Ultra-dense strip (>65 notes, e.g. Ravel 32nd notes) splits cleanly into dedicated single-bar windows
    ancs_ultra = {1: [{"kind": "note"}] * 35, 2: [{"kind": "note"}] * 30, 3: [{"kind": "note"}] * 32}
    assert _plan_density_windows(job_g, ancs_ultra) == [(0, 0), (1, 1), (2, 2)]
    assert WINDOW_PLAN_VERSION >= 2


def test_vocal_and_percussion_job_classification_and_routing() -> None:
    from app.score_cropper import _is_vocal_unit
    from app.step4_omr.copista_draft import is_percussion_job, is_vocal_job
    from app.step4_omr.vlm_reader import merge_strip_and_single_bar_measure
    from app.step4_omr.xml_compiler import _instrument_family

    # Vocal detection: Bass Voice / Alto Voice / Soprano / 独唱 = True
    for cname, lzh in [
        ("Soprano Voice", "女高音"),
        ("Alto Voice", "女低音"),
        ("Tenor Voice", "男高音"),
        ("Bass Voice", "男低音"),
        ("", "独唱"),
    ]:
        jv = _make_dummy_job(is_grand=False, n_staves=1)
        jv.canonical_instrument = cname
        jv.label_zh = lzh
        assert is_vocal_job(jv) is True, (cname, lzh)
        assert _is_vocal_unit({"canonical_instrument": cname, "label_zh": lzh}) is True, (cname, lzh)

    # Ambiguous instrumental names: French Altos (Viola), Basses (Double Bass), Soprano/Alto/Tenor/Baritone Sax,
    # Tenor/Bass Trombone, Baritone Horn, Bass Drum -> MUST NEVER be misclassified as vocal!
    for cname, lzh, players in [
        ("Violas", "中提琴", ["Altos"]),
        ("Double Basses", "低音提琴", ["Basses"]),
        ("Altos", "", ["Altos"]),
        ("Basses", "", ["Basses"]),
        ("Alto", "", ["Alto"]),
        ("Soprano Saxophone", "高音萨克斯", []),
        ("Alto Saxophone", "中音萨克斯", []),
        ("Tenor Saxophone", "次中音萨克斯", []),
        ("Baritone Saxophone", "上低音萨克斯", []),
        ("Tenor Trombone", "次中音长号", []),
        ("Baritone Horn", "上低音号", []),
        ("Bass Drum", "大鼓", []),
    ]:
        ji = _make_dummy_job(is_grand=False, n_staves=1)
        ji.canonical_instrument = cname
        ji.label_zh = lzh
        assert is_vocal_job(ji) is False, (cname, lzh)
        assert _is_vocal_unit({"canonical_instrument": cname, "label_zh": lzh, "players": players}) is False, (cname, lzh, players)

    assert _instrument_family("Altos") == "strings"
    assert _instrument_family("Basses") == "strings"
    assert _instrument_family("Alto Voice") == "vocal"
    assert _instrument_family("Bass Voice") == "vocal"
    assert _instrument_family("Soprano Saxophone") == "woodwind"
    assert _instrument_family("Tenor Trombone") == "brass"

    # Unpitched percussion: must NOT auto-skip when all_rest=False (Copista can miss x/triangle/diamond heads!)
    j_perc = _make_dummy_job(is_grand=False, n_staves=1)
    j_perc.canonical_instrument = "Triangle"
    j_perc.is_unpitched = True
    j_perc.staff_type = "1-line"
    j_perc.all_rest = False
    assert is_percussion_job(j_perc) is True
    dm_zero = {1: {"note_count": 0, "sub16_count": 0, "sub32_count": 0, "anchor_accid_count": 0, "det_accid_count": 0, "total_extra_marks": 0, "ink_ratio_corridor": 0.010}}
    assert classify_unit_density_tier(j_perc, dm_zero)[0] == "dense"
    # When Step 3 also confirmed all_rest=True and ink<0.015 -> skip is allowed
    j_perc.all_rest = True
    assert classify_unit_density_tier(j_perc, dm_zero)[0] == "skip"

    # Max Pass 1 + Pass 2 merge: preserves Pass 1 lyrics if Pass 2 dropped them, and flags notehead disagreement!
    strip_m = {
        "global_m": 1,
        "time_sig": "2/4",
        "voices": [{
            "voice": 1,
            "default_staff": 1,
            "events": [
                {"kind": "note", "pitch": "E4", "type": "quarter", "notehead": "x", "lyrics": [{"number": 1, "syllabic": "single", "text": "Dieu!"}]},
                {"kind": "note", "pitch": "E4", "type": "quarter"},
            ],
        }],
    }
    single_m = {
        "global_m": 1,
        "time_sig": "2/4",
        "voices": [{
            "voice": 1,
            "default_staff": 1,
            "events": [
                {"kind": "note", "pitch": "E4", "type": "quarter", "notehead": "circle-x"},
                {"kind": "note", "pitch": "E4", "type": "quarter"},
            ],
        }],
    }
    merged = merge_strip_and_single_bar_measure(strip_m, single_m, "2/4")
    assert merged["voices"][0]["events"][0].get("lyrics")[0]["text"] == "Dieu!"
    assert "_max_pass_disagreement" in merged


def test_low_relaxed_density_and_multi_strip_batch_planning() -> None:
    from app.step4_omr.copista_draft import plan_low_multi_strip_batches

    # 1. Clean light-16th strip (max_s16=6, max_acc=2, 0 32nd, 0 grace): dense in 'high', simple in 'low'
    j_light16 = _make_dummy_job(is_grand=False, n_staves=1)
    j_light16.unit_key = "p001_s01_u01"
    j_light16.unit_idx = 1
    dm_light16 = {1: {"note_count": 8, "sub16_count": 6, "sub32_count": 0, "grace_count": 0, "chord_note_count": 0, "voice_count": 1, "anchor_accid_count": 2, "det_accid_count": 2, "total_extra_marks": 5, "ink_ratio_corridor": 0.05}}
    assert classify_unit_density_tier(j_light16, dm_light16, relaxed=False)[0] == "dense"
    assert classify_unit_density_tier(j_light16, dm_light16, relaxed=True)[0] == "simple"

    # 2. Sparse strip with dense accidentals (>=4), grace note, or 32nd note: stays dense in BOTH 'high' and 'low'!
    j_atonal = _make_dummy_job(is_grand=False, n_staves=1)
    j_atonal.unit_key = "p001_s01_u02"
    j_atonal.unit_idx = 2
    dm_atonal = {1: {"note_count": 5, "sub16_count": 2, "sub32_count": 0, "grace_count": 0, "chord_note_count": 0, "voice_count": 1, "anchor_accid_count": 4, "det_accid_count": 4, "total_extra_marks": 6, "ink_ratio_corridor": 0.05}}
    assert classify_unit_density_tier(j_atonal, dm_atonal, relaxed=True)[0] == "dense"

    dm_s32 = {1: {"note_count": 6, "sub16_count": 2, "sub32_count": 2, "grace_count": 0, "chord_note_count": 0, "voice_count": 1, "anchor_accid_count": 1, "det_accid_count": 1, "total_extra_marks": 3, "ink_ratio_corridor": 0.05}}
    assert classify_unit_density_tier(j_atonal, dm_s32, relaxed=True)[0] == "dense"

    # Monotonicity: paired brass/woodwind (high=simple) must NEVER be promoted to dense in 'low'
    dm_paired = {1: {"note_count": 8, "sub16_count": 0, "sub32_count": 0, "grace_count": 0, "chord_note_count": 4, "voice_count": 2, "anchor_accid_count": 2, "det_accid_count": 2, "total_extra_marks": 4, "ink_ratio_corridor": 0.05}}
    assert classify_unit_density_tier(j_atonal, dm_paired, relaxed=False)[0] == "simple"
    assert classify_unit_density_tier(j_atonal, dm_paired, relaxed=True)[0] == "simple"

    # 3. Monophonic simple strips batch together; chord & tremolo simple strips stay single-strip!
    j_mono2 = _make_dummy_job(is_grand=False, n_staves=1)
    j_mono2.unit_key = "p001_s01_u03"
    j_mono2.unit_idx = 3
    dm_mono2 = {1: {"note_count": 4, "sub16_count": 0, "sub32_count": 0, "grace_count": 0, "chord_note_count": 0, "voice_count": 1, "anchor_accid_count": 1, "det_accid_count": 1, "total_extra_marks": 4, "ink_ratio_corridor": 0.04}}

    j_chord = _make_dummy_job(is_grand=False, n_staves=1)
    j_chord.unit_key = "p001_s01_u04"
    j_chord.unit_idx = 4
    dm_chord = {1: {"note_count": 6, "sub16_count": 0, "sub32_count": 0, "grace_count": 0, "chord_note_count": 3, "voice_count": 1, "anchor_accid_count": 2, "det_accid_count": 2, "total_extra_marks": 2, "ink_ratio_corridor": 0.04}}

    j_trem = _make_dummy_job(is_grand=False, n_staves=1)
    j_trem.unit_key = "p001_s01_u05"
    j_trem.unit_idx = 5
    dm_trem = {1: {"note_count": 6, "sub16_count": 0, "sub32_count": 0, "grace_count": 0, "chord_note_count": 0, "voice_count": 1, "anchor_accid_count": 0, "det_accid_count": 0, "total_extra_marks": 2, "ink_ratio_corridor": 0.04}}
    trem_ancs = [{"kind": "note", "pitch_draft": "D2" if i % 2 == 0 else "F2"} for i in range(6)]

    s4a_by_u = {
        j_light16.unit_key: {"measures": [{"global_m": 1, "density": dm_light16[1], "anchors": []}], "eco_local_eligible": False, "reading_windows": [{"window_file": "w1.png"}]},
        j_mono2.unit_key: {"measures": [{"global_m": 1, "density": dm_mono2[1], "anchors": []}], "eco_local_eligible": False, "reading_windows": [{"window_file": "w1.png"}]},
        j_chord.unit_key: {"measures": [{"global_m": 1, "density": dm_chord[1], "anchors": []}], "eco_local_eligible": False, "reading_windows": [{"window_file": "w1.png"}]},
        j_trem.unit_key: {"measures": [{"global_m": 1, "density": dm_trem[1], "anchors": trem_ancs}], "eco_local_eligible": False, "reading_windows": [{"window_file": "w1.png"}]},
    }
    batches, bkeys = plan_low_multi_strip_batches([j_light16, j_mono2, j_chord, j_trem], s4a_by_u)
    assert len(batches) == 1 and len(batches[0]) == 2, batches
    assert bkeys == {j_light16.unit_key, j_mono2.unit_key}, bkeys


if __name__ == "__main__":
    test_1line_percussion_preserves_subdivisions_and_attrs()
    test_density_metrics_separate_empty_simple_and_dense_bars()
    test_3tier_router_and_whole_strip_window_planning()
    test_vocal_and_percussion_job_classification_and_routing()
    test_low_relaxed_density_and_multi_strip_batch_planning()
    print("ALL_COPISTA_DENSITY_TESTS_PASSED")
