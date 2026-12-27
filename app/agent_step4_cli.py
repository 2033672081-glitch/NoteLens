"""Universal Desktop Agent CLI for Step 4 ('high' preset) OMR + Step 5 Full-Score Synthesis.

Lets ANY local desktop Agent with file-read, image-view, and shell-exec capabilities
(Antigravity, WorkBuddy, Claude Code, Codex, Cursor, OpenClaw, Cline, Trae, etc.)
execute the exact Step 4 'high'-preset workflow without any external API key or MCP setup:

  1. prepare : Run Step 4a locally ($0), skip all-rest units, generate exact per-window
               prompts + image paths in `step4_omr/agent_tasks/manifest.json`.
  2. status  : Report completed vs pending windows by page (supports multi-session resume).
  3. save    : Validate one window's transcribed JSON (immediate beat-conservation check)
               and atomically save to `step4_omr/agent_windows/<unit>__<win>.json`.
  4. marks-review : Compare saved expression, text and articulations with the page images.
  5. compile : Stitch all saved windows, run Step 4c verification + MusicXML compilation +
               Step 5 full-score/part synthesis + post-compile integrity audit.
"""
from __future__ import annotations

import argparse
import json
import os
import math
import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_COPISTERIA_SRC = PROJECT_ROOT / "vendor" / "copisteria" / "src"
for _p in (str(PROJECT_ROOT), str(_COPISTERIA_SRC)):
    if Path(_p).exists() and _p not in sys.path:
        sys.path.insert(0, _p)

from app.step4_omr.copista_draft import (
    DUR_ABBREV,
    classify_unit_density_tier,
    compute_cross_staff_meter_candidates,
    decide_fine_grained_staff_split,
    detect_corridor_hairpins_for_job,
    detect_corridor_octave_lines_for_job,
    is_vocal_job,
    measure_beam_stack_sp_on_gray,
    render_workbuddy_focus_plates,
    render_workbuddy_macro_views,
    render_workbuddy_meter_strips,
    render_workbuddy_spanner_plate,
    render_workbuddy_spanner_plates_packed,
    render_workbuddy_windows,
    run_step4a,
)
from app.step4_omr.ghost_reviewer import run_step4c
from app.step4_omr.loader import load_step4_jobs
from app.step4_omr.pipeline import compile_preview_musicxml
from app.step4_omr.schema import atomic_write_json, parse_tremolo
from app.step4_omr.verifier import verify_measure
from app.step4_omr.vlm_reader import (
    _build_window_prompt,
    _initial_entry_state,
    _measure_beat_error,
    extract_json_object,
    stitch_unit_measures,
)
from app.step5_synth import run_step5_synthesis


def get_roster_out_root() -> Path:
    from app.paths import get_roster_out_root as _resolve_root

    return _resolve_root()


def resolve_run_dir(run_dir_or_id: str | None = None, *, require_step3: bool = True) -> Path:
    """Resolve an explicit run dir, a run_id / suffix, or automatically pick the latest run."""
    raw = str(run_dir_or_id or "").strip().strip('"')
    root = get_roster_out_root()
    marker = "step3_page_layout.json" if require_step3 else "step2_roster.json"
    if raw:
        p = Path(raw)
        if p.is_dir() and (p / marker).exists():
            return p
        cand = root / raw
        if cand.is_dir() and (cand / marker).exists():
            return cand
        matches = [
            d for d in root.iterdir()
            if d.is_dir() and (d / marker).exists()
            and (d.name == raw or d.name.endswith("_" + raw) or raw in d.name)
        ]
        matches.sort(key=lambda d: (d / marker).stat().st_mtime, reverse=True)
        if matches:
            return matches[0]
        stage_lbl = "第 3 步" if require_step3 else "第 2 步"
        raise FileNotFoundError(f"找不到已完成{stage_lbl}的任务目录：{raw}")

    dirs = [d for d in root.iterdir() if d.is_dir() and (d / marker).exists()]
    if not dirs:
        stage_lbl = "第 3 步" if require_step3 else "第 2 步"
        raise FileNotFoundError(f"在 {root} 下未找到已完成{stage_lbl}的乐谱任务")
    dirs.sort(key=lambda d: (d / marker).stat().st_mtime, reverse=True)
    return dirs[0]


def _win_fname(uk: str, wf: str) -> str:
    return f"{re.sub(r'[^a-zA-Z0-9_-]+', '_', uk)}__{re.sub(r'[^a-zA-Z0-9_-]+', '_', Path(wf).stem)}.json"


_DUR_Q_MAP: dict[str, float] = {
    "whole": 4.0,
    "half": 2.0,
    "quarter": 1.0,
    "eighth": 0.5,
    "16th": 0.25,
    "32nd": 0.125,
    "64th": 0.0625,
}


def _tasks_dir(run_dir: Path) -> Path:
    return run_dir / "step4_omr" / "agent_tasks"


def _windows_dir(run_dir: Path) -> Path:
    return run_dir / "step4_omr" / "agent_windows"


def _load_s4a(run_dir: Path) -> dict[str, Any]:
    return json.loads((run_dir / "step4_omr" / "step4a_copista.json").read_text(encoding="utf-8"))


def _classify_unit(job: Any, u4a: dict[str, Any]) -> tuple[str, str]:
    density_by_m = {
        int(m["global_m"]): (m.get("density") or {})
        for m in (u4a.get("measures") or [])
        if m.get("global_m") is not None
    }
    return classify_unit_density_tier(job, density_by_m)


def _entry_state_for_window(
    base_entry_state: dict[str, Any],
    win_start_m: int,
    staves_matched: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Carry any intra-system mid-bar clef changes (`global_m < win_start_m`) from Step 4a
    `staves_matched[].clef_events` into a subsequent window's `entry_state` so later bars
    in the same system (e.g. M2 after an M1 mid-bar F4 clef) display and enter with the true active clef."""
    out = json.loads(json.dumps(base_entry_state, ensure_ascii=False))
    if not staves_matched or win_start_m <= 1:
        return out
    staves_list = out.get("staves")
    if not isinstance(staves_list, list):
        return out
    st_by_idx = {
        int(s.get("staff") or (i + 1)): s
        for i, s in enumerate(staves_list)
        if isinstance(s, dict)
    }
    for sm in staves_matched:
        if not isinstance(sm, dict):
            continue
        st_i = int(sm.get("staff_local_idx") or 1)
        st_rec = st_by_idx.get(st_i)
        if st_rec is None:
            continue
        evs_before = [
            ce for ce in (sm.get("clef_events") or [])
            if isinstance(ce, dict)
            and ce.get("clef")
            and (
                int(ce.get("global_m") or 0) < int(win_start_m)
                or (int(ce.get("global_m") or 0) == int(win_start_m) and bool(ce.get("courtesy_from_prev_bar")))
            )
        ]
        if not evs_before:
            continue
        evs_before.sort(key=lambda c: (int(c.get("global_m") or 0), float(c.get("cx_clean") or 0.0)))
        last_cl = str(evs_before[-1]["clef"]).strip()
        if last_cl:
            st_rec["clef"] = last_cl
    return out


_POLY_DUR_Q: dict[str, float] = {
    "breve": 8.0,
    "whole": 4.0,
    "half": 2.0,
    "quarter": 1.0,
    "eighth": 0.5,
    "16th": 0.25,
    "32nd": 0.125,
    "64th": 0.0625,
}
_POLY_Q_TO_TYPE: list[tuple[float, str]] = [
    (0.0625, "64th"),
    (0.125, "32nd"),
    (0.25, "16th"),
    (0.5, "eighth"),
    (1.0, "quarter"),
    (2.0, "half"),
]


def _poly_anchor_q(a: dict[str, Any]) -> float:
    if a.get("chord") or a.get("grace"):
        return 0.0
    q = _POLY_DUR_Q.get(str(a.get("type_draft") or "quarter").strip().lower(), 0.25)
    dots = int(a.get("dots") or 0)
    if dots == 1:
        q *= 1.5
    elif dots == 2:
        q *= 1.75
    tup = a.get("tuplet_draft")
    if isinstance(tup, dict) and tup.get("actual") and tup.get("normal"):
        try:
            q *= float(tup["normal"]) / float(tup["actual"])
        except Exception:
            pass
    return q


def _normalize_polyphonic_bar_anchors(
    gm: int,
    ancs: list[dict[str, Any]],
    *,
    bar_q: float | None = None,
    is_unmeasured: bool = False,
    clean_gray: Any = None,
    staves_matched: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """General-purpose deterministic cleanup for Step 4a polyphonic single-staff anchors before rendering
    WorkBuddy text & JSON skeletons (returns shallow-copied anchors; never mutates cached s4a):
      1) Stem-direction voice unification: on 2-voice single staves where v_hi is predominantly stem-up
         and v_lo is stem-down/none, move stray stem-up notes back to v_hi (and stem-down back to v_lo),
         then re-cluster simultaneous chord tones within each voice (`<= 0.55*sp`).
      2) Shared printed rest cloning: when one voice on a 2-voice staff owns shared printed rests sitting
         in empty horizontal gaps of the other voice (which has 0 rests), clone those rests into the other
         voice (and normalize alternating 1-to-1 flag misreads like 8th vs 16th when exact beat math matches).
      3) Over-budget 3-beam (`32nd`) upgrade: on measured bars where a voice overshoots `bar_q + 0.20`,
         measure local pixel beam-stack thickness on adjacent 16th pairs via `measure_beam_stack_sp_on_gray`
         and upgrade unmistakable 3-beam stacks (`>= 1.45 sp`) from `16th` -> `32nd` when it improves beat fit."""
    if not ancs:
        return []
    out = [dict(a) for a in ancs]
    sm_by_st = {
        int(s.get("staff_local_idx") or 1): s
        for s in (staves_matched or [])
        if isinstance(s, dict)
    }

    staves_present = sorted({int(a.get("staff") or 1) for a in out})
    for st_i in staves_present:
        sm_s = sm_by_st.get(st_i) or {}
        sp_s = max(5.0, float(sm_s.get("sp") or 10.0))
        y0_s_st = float(sm_s.get("y0_clean") or 0.0)
        y1_s_st = float(sm_s.get("y1_clean") or (y0_s_st + 4.0 * sp_s if y0_s_st > 0.0 else 0.0))

        # --- Step E: Universal Copista false-positive purge (before voice/chord cleanup) ---
        # E1) Isolated bogus `whole` note colliding with a beamed note (almost always a printed tuplet
        #     digit `3`/`6` sitting right beneath an eighth/16th notehead; also clears bogus chord=True on that note).
        # E2) Bogus ledger-line `half`/`whole` rest sitting >1.2*sp below the bottom staff line right beneath a bass note.
        if not is_unmeasured and bar_q is not None and bar_q > 0.0:
            drop_ids_e: set[int] = set()
            st_cur_e = [a for a in out if int(a.get("staff") or 1) == st_i]
            # E1: bogus colliding whole note
            for vc_e in sorted({int(a.get("voice") or 1) for a in st_cur_e}):
                v_ev_e = [a for a in st_cur_e if int(a.get("voice") or 1) == vc_e and a.get("kind") == "note" and not a.get("grace")]
                wholes_e = [a for a in v_ev_e if str(a.get("type_draft") or "").lower() == "whole"]
                beamed_e = [a for a in v_ev_e if str(a.get("type_draft") or "").lower() in ("eighth", "16th", "32nd", "64th")]
                if wholes_e and len(beamed_e) >= 6:
                    q_non_w = sum(_poly_anchor_q(a) for a in v_ev_e if a not in wholes_e)
                    if q_non_w >= 0.85 * bar_q:
                        for aw in wholes_e:
                            cx_w = float(aw.get("cx_clean") or 0.0)
                            col_b = [ab for ab in beamed_e if abs(float(ab.get("cx_clean") or 0.0) - cx_w) <= 0.65 * sp_s]
                            if col_b:
                                drop_ids_e.add(id(aw))
                                for ab in col_b:
                                    ab["chord"] = False
            # E2: bogus ledger-line half/whole rest far below bottom staff line underneath a hollow bass note
            if y1_s_st > 0.0:
                bass_h = [
                    a for a in st_cur_e
                    if a.get("kind") == "note" and not a.get("grace")
                    and str(a.get("type_draft") or "").lower() in ("half", "whole")
                ]
                for ar in st_cur_e:
                    if ar.get("kind") == "rest" and str(ar.get("type_draft") or "").lower() in ("half", "whole"):
                        cy_r = float(ar.get("cy_clean") or 0.0)
                        cx_r = float(ar.get("cx_clean") or 0.0)
                        if cy_r > y1_s_st + 1.2 * sp_s and any(abs(float(bn.get("cx_clean") or 0.0) - cx_r) <= 1.5 * sp_s for bn in bass_h):
                            drop_ids_e.add(id(ar))
            if drop_ids_e:
                out = [a for a in out if id(a) not in drop_ids_e]

        st_items = [a for a in out if int(a.get("staff") or 1) == st_i]
        voices_here = sorted({int(a.get("voice") or 1) for a in st_items})

        # --- Step F0: Reunite fake-split same-chord voices (no opposing stems, 100% coincident same-duration onsets) ---
        # Copista occasionally tags upper chord tones of a single chord (e.g. D#4+F#4 above G#3 at the exact same x)
        # as a second voice (v6) with no opposing stem and zero independent onsets, tricking the LLM into stretching
        # both voices into giant stacked half-note chords to fill 4/4!
        if len(voices_here) == 2:
            _v_a, _v_b = voices_here[0], voices_here[1]
            _it_a = [a for a in st_items if int(a.get("voice") or 1) == _v_a]
            _it_b = [a for a in st_items if int(a.get("voice") or 1) == _v_b]
            _main_v, _sub_v, _main_it, _sub_it = (_v_a, _v_b, _it_a, _it_b) if len(_it_a) >= len(_it_b) else (_v_b, _v_a, _it_b, _it_a)
            if (
                _sub_it
                and not any(a.get("kind") == "rest" for a in _sub_it)
                and not any(a.get("stem_both") for a in st_items)
            ):
                _stems_main = {str(a.get("stem") or "") for a in _main_it if a.get("stem") in ("up", "down")}
                _stems_sub = {str(a.get("stem") or "") for a in _sub_it if a.get("stem") in ("up", "down")}
                _has_opposing_stems = bool(_stems_main and _stems_sub and _stems_main != _stems_sub)
                if not _has_opposing_stems:
                    _all_coincide = all(
                        a.get("kind") == "note"
                        and not a.get("grace")
                        and any(
                            b.get("kind") == "note"
                            and not b.get("grace")
                            and abs(float(a.get("cx_clean") or 0.0) - float(b.get("cx_clean") or 0.0)) <= 0.65 * sp_s
                            and str(a.get("type_draft") or "").lower() == str(b.get("type_draft") or "").lower()
                            and int(a.get("dots") or 0) == int(b.get("dots") or 0)
                            for b in _main_it
                        )
                        for a in _sub_it
                    )
                    if _all_coincide:
                        for a in _sub_it:
                            a["voice"] = _main_v
                            a["chord"] = True
                        # Ensure canonical lower voice id (e.g. v5 instead of v6)
                        if _main_v != _v_a:
                            for a in st_items:
                                a["voice"] = _v_a
                        voices_here = sorted({int(a.get("voice") or 1) for a in st_items})

        # --- Step F: Sustained hollow-note bass voice separation + over-budget 2nd-interval / split-unison chord reunification ---
        if not is_unmeasured and bar_q is not None and bar_q > 0.0 and st_items:
            # F1: When a multi-voice staff has half/whole bass notes that by themselves sum to bar_q (e.g. two C#3/half = 4.0q),
            # cleanly separate those hollow bass notes into v_lo and all shorter beamed notes & rests into v_hi.
            if len(voices_here) >= 2:
                v_hi_f, v_lo_f = voices_here[0], voices_here[1]
                hollow_n = [
                    a for a in st_items
                    if a.get("kind") == "note" and not a.get("grace")
                    and str(a.get("type_draft") or "").lower() in ("half", "whole")
                ]
                short_n = [
                    a for a in st_items
                    if a.get("kind") == "note" and not a.get("grace")
                    and str(a.get("type_draft") or "").lower() in ("quarter", "eighth", "16th", "32nd", "64th")
                ]
                if hollow_n and len(short_n) >= 4:
                    q_h_f = sum(_poly_anchor_q(a) for a in hollow_n if not a.get("chord"))
                    if abs(q_h_f - bar_q) <= 0.05:
                        # Confirm hollow notes aren't already cleanly separated with both voices exactly bar_q
                        q_vhi_cur = sum(_poly_anchor_q(a) for a in st_items if int(a.get("voice") or 1) == v_hi_f)
                        q_vlo_cur = sum(_poly_anchor_q(a) for a in st_items if int(a.get("voice") or 1) == v_lo_f)
                        if abs(q_vhi_cur - bar_q) > 0.15 or abs(q_vlo_cur - bar_q) > 0.15 or len(voices_here) > 2:
                            hollow_ids = {id(a) for a in hollow_n}
                            for a in st_items:
                                if id(a) in hollow_ids:
                                    a["voice"] = v_lo_f
                                else:
                                    a["voice"] = v_hi_f
                            voices_here = sorted({int(a.get("voice") or 1) for a in st_items})

            # F2: Over-budget 2nd-interval / split-unison same-stem chord cluster reunification:
            # In piano engraving, 2nds (D#4+E#4) and split unisons (E♮4+E#4) sit on opposite sides of the
            # same vertical stem (dx ~ 1.1-1.9*sp, total cluster span <= 3.15*sp). When Copista splits them
            # into sequential notes causing an over-budget voice, reunite them if doing so closes to bar_q!
            for vc_f in sorted({int(a.get("voice") or 1) for a in st_items}):
                v_all_f = [a for a in st_items if int(a.get("voice") or 1) == vc_f]
                q_old_f = sum(_poly_anchor_q(a) for a in v_all_f)
                if q_old_f <= bar_q + 0.20:
                    continue
                v_notes_f = sorted(
                    [a for a in v_all_f if a.get("kind") == "note" and not a.get("grace")],
                    key=lambda x: (float(x.get("cx_clean") or 0.0), -float(x.get("cy_clean") or 0.0)),
                )
                v_rest_xs = [float(a.get("cx_clean") or 0.0) for a in v_all_f if a.get("kind") == "rest"]
                if len(v_notes_f) < 3:
                    continue
                # Never horizontally merge monophonic 32nd/64th scale runs (e.g. Ravel M06 chromatic 32nds/64ths)
                # into fake 2nd-interval chords: fast scale notes are naturally spaced 1.3-1.9*sp apart!
                _fast32_cnt = sum(1 for a in v_notes_f if str(a.get("type_draft") or "").lower() in ("32nd", "64th"))
                _existing_chord_cnt = sum(1 for a in v_notes_f if a.get("chord"))
                if _fast32_cnt >= 6 and _existing_chord_cnt == 0:
                    continue
                cand_cls: list[list[dict[str, Any]]] = []
                cur_cl: list[dict[str, Any]] = []
                for an in v_notes_f:
                    cx_an = float(an.get("cx_clean") or 0.0)
                    td_an = str(an.get("type_draft") or "").lower()
                    if (
                        cur_cl
                        and td_an in ("quarter", "eighth", "16th")
                        and str(cur_cl[-1].get("type_draft") or "").lower() in ("quarter", "eighth", "16th")
                        and (cx_an - float(cur_cl[-1].get("cx_clean") or 0.0)) <= 1.95 * sp_s
                        and (cx_an - float(cur_cl[0].get("cx_clean") or 0.0)) <= 3.15 * sp_s
                        and not any(float(cur_cl[-1].get("cx_clean") or 0.0) < rx < cx_an for rx in v_rest_xs)
                    ):
                        cur_cl.append(an)
                    else:
                        if cur_cl:
                            cand_cls.append(cur_cl)
                        cur_cl = [an]
                if cur_cl:
                    cand_cls.append(cur_cl)

                valid_merges: list[tuple[list[dict[str, Any]], str]] = []
                for cl in cand_cls:
                    if len(cl) < 2:
                        continue
                    t_set = [str(x.get("type_draft") or "").lower() for x in cl]
                    if not any(t in ("eighth", "16th", "32nd") for t in t_set):
                        continue
                    all_vert = all(
                        abs(float(cl[ii + 1].get("cx_clean") or 0.0) - float(cl[ii].get("cx_clean") or 0.0)) <= 0.55 * sp_s
                        for ii in range(len(cl) - 1)
                    )
                    has_sec_pair = any(
                        abs(float(cl[ii].get("cy_clean") or 0.0) - float(cl[jj].get("cy_clean") or 0.0)) <= 0.90 * sp_s
                        for ii in range(len(cl))
                        for jj in range(ii + 1, len(cl))
                    )
                    if all_vert or has_sec_pair:
                        if "16th" in t_set and "eighth" not in t_set:
                            t_c = "16th"
                        elif "eighth" in t_set:
                            t_c = "eighth"
                        elif "16th" in t_set:
                            t_c = "16th"
                        else:
                            t_c = t_set[0]
                        valid_merges.append((cl, t_c))

                if valid_merges:
                    merged_ids = {id(x) for cl, _ in valid_merges for x in cl}
                    q_other = sum(_poly_anchor_q(a) for a in v_all_f if id(a) not in merged_ids)
                    q_merged = sum(_DUR_Q_MAP.get(t_c, 0.5) for _, t_c in valid_merges)
                    q_new_f = q_other + q_merged
                    if q_new_f <= q_old_f - 0.35 and abs(q_new_f - bar_q) <= max(0.30, 0.10 * bar_q):
                        for cl, t_c in valid_merges:
                            cl.sort(key=lambda x: -float(x.get("cy_clean") or 0.0))
                            r_cx = cl[0].get("cx_clean")
                            for ci, x in enumerate(cl):
                                x["chord"] = (ci > 0)
                                x["cx_clean"] = r_cx
                                x["type_draft"] = t_c

        # --- Step A: Stem-direction voice unification + per-voice chord re-clustering ---
        if len(voices_here) == 2:
            v_hi, v_lo = voices_here[0], voices_here[1]
            hi_notes = [a for a in st_items if int(a.get("voice") or 1) == v_hi and a.get("kind") == "note"]
            lo_notes = [a for a in st_items if int(a.get("voice") or 1) == v_lo and a.get("kind") == "note"]
            up_hi = sum(1 for a in hi_notes if str(a.get("stem") or "").lower() == "up")
            dn_hi = sum(1 for a in hi_notes if str(a.get("stem") or "").lower() == "down")
            up_lo = sum(1 for a in lo_notes if str(a.get("stem") or "").lower() == "up")
            if (
                up_hi >= 3
                and (dn_hi == 0 or up_hi >= 4 * dn_hi)
                and lo_notes
                and up_lo < len(lo_notes)
                and up_lo <= max(2, int(0.45 * len(lo_notes)))
            ):
                moved_any = False
                for a in st_items:
                    if a.get("kind") != "note":
                        continue
                    st_dir = str(a.get("stem") or "").lower()
                    vc_cur = int(a.get("voice") or 1)
                    if vc_cur == v_lo and st_dir == "up":
                        a["voice"] = v_hi
                        a["chord"] = False
                        moved_any = True
                    elif vc_cur == v_hi and st_dir == "down":
                        a["voice"] = v_lo
                        a["chord"] = False
                        moved_any = True
                # Re-cluster simultaneous chord notes WITHIN each voice (fixes split dyads like #22/#24 & #50/#52)
                for vc_t in (v_hi, v_lo):
                    v_notes = [a for a in st_items if int(a.get("voice") or 1) == vc_t and a.get("kind") == "note" and not a.get("grace")]
                    v_notes.sort(key=lambda x: (float(x.get("cx_clean") or 0.0), -float(x.get("cy_clean") or 0.0)))
                    cluster: list[dict[str, Any]] = []
                    clusters: list[list[dict[str, Any]]] = []
                    for a in v_notes:
                        if cluster and abs(float(a.get("cx_clean") or 0.0) - float(cluster[0].get("cx_clean") or 0.0)) <= 0.55 * sp_s:
                            cluster.append(a)
                        else:
                            if cluster:
                                clusters.append(cluster)
                            cluster = [a]
                    if cluster:
                        clusters.append(cluster)
                    for cl in clusters:
                        cl.sort(key=lambda x: -float(x.get("cy_clean") or 0.0))
                        # If a dyad has mixed durations (e.g. eighth + 16th), align to the root (preferring 16th if present)
                        t_vals = [str(x.get("type_draft") or "") for x in cl]
                        t_common = "16th" if ("16th" in t_vals and "eighth" in t_vals) else (t_vals[0] if t_vals else "quarter")
                        for ci, x in enumerate(cl):
                            x["chord"] = (ci > 0)
                            if ci > 0:
                                x["cx_clean"] = cl[0].get("cx_clean")
                            if len(cl) >= 2 and x.get("type_draft") in ("eighth", "16th") and t_common in ("eighth", "16th"):
                                x["type_draft"] = t_common

            # --- Step A2: Interleaved torn single-stream voice merge ---
            # When Copista tears one continuous stream (e.g. Ravel 32nd-note arpeggios with mixed stem
            # directions) into v_hi + v_lo with 0 rests, disjoint x-onsets, both voices severely
            # under-budget, and (q_hi + q_lo) matching bar_q much better than either voice alone,
            # merge them chronologically into v_hi so weak models start from a beat-valid single stream.
            if not is_unmeasured and bar_q is not None and bar_q > 0.0:
                hi_all_a2 = [a for a in st_items if int(a.get("voice") or 1) == v_hi]
                lo_all_a2 = [a for a in st_items if int(a.get("voice") or 1) == v_lo]
                hi_r_a2 = [a for a in hi_all_a2 if a.get("kind") == "rest"]
                lo_r_a2 = [a for a in lo_all_a2 if a.get("kind") == "rest"]
                if not hi_r_a2 and not lo_r_a2 and hi_all_a2 and lo_all_a2:
                    q_hi_a2 = sum(_poly_anchor_q(a) for a in hi_all_a2)
                    q_lo_a2 = sum(_poly_anchor_q(a) for a in lo_all_a2)
                    q_sum_a2 = q_hi_a2 + q_lo_a2
                    q_max_a2 = max(q_hi_a2, q_lo_a2)
                    if (
                        q_hi_a2 < bar_q * 0.85
                        and q_lo_a2 < bar_q * 0.85
                        and abs(q_sum_a2 - bar_q) <= max(1.0, 0.25 * bar_q)
                        and abs(q_sum_a2 - bar_q) < abs(q_max_a2 - bar_q) - 0.35
                    ):
                        xs_hi = sorted(float(a.get("cx_clean") or 0.0) for a in hi_all_a2 if a.get("kind") == "note" and not a.get("chord") and not a.get("grace"))
                        xs_lo = sorted(float(a.get("cx_clean") or 0.0) for a in lo_all_a2 if a.get("kind") == "note" and not a.get("chord") and not a.get("grace"))
                        sh_xs, lg_xs = (xs_hi, xs_lo) if len(xs_hi) <= len(xs_lo) else (xs_lo, xs_hi)
                        if sh_xs and lg_xs:
                            ov_a2 = sum(1 for x in sh_xs if any(abs(x - y) <= 0.75 * sp_s for y in lg_xs))
                            if (ov_a2 / float(len(sh_xs))) <= 0.15:
                                for a in lo_all_a2:
                                    a["voice"] = v_hi
                                    a["chord"] = False
                                # Re-cluster simultaneous chord notes in merged v_hi
                                m_notes = [a for a in st_items if int(a.get("voice") or 1) == v_hi and a.get("kind") == "note" and not a.get("grace")]
                                m_notes.sort(key=lambda x: (float(x.get("cx_clean") or 0.0), -float(x.get("cy_clean") or 0.0)))
                                m_cl: list[dict[str, Any]] = []
                                m_cls: list[list[dict[str, Any]]] = []
                                for a in m_notes:
                                    if m_cl and abs(float(a.get("cx_clean") or 0.0) - float(m_cl[0].get("cx_clean") or 0.0)) <= 0.55 * sp_s:
                                        m_cl.append(a)
                                    else:
                                        if m_cl:
                                            m_cls.append(m_cl)
                                        m_cl = [a]
                                if m_cl:
                                    m_cls.append(m_cl)
                                for cl in m_cls:
                                    cl.sort(key=lambda x: -float(x.get("cy_clean") or 0.0))
                                    for ci, x in enumerate(cl):
                                        x["chord"] = (ci > 0)
                                        if ci > 0:
                                            x["cx_clean"] = cl[0].get("cx_clean")

            # --- Step B: Shared printed rest cloning on 2-voice measured staves ---
            if not is_unmeasured and bar_q is not None and bar_q > 0.0:
                hi_all = [a for a in st_items if int(a.get("voice") or 1) == v_hi]
                lo_all = [a for a in st_items if int(a.get("voice") or 1) == v_lo]
                hi_rests = [a for a in hi_all if a.get("kind") == "rest"]
                lo_rests = [a for a in lo_all if a.get("kind") == "rest"]
                src_v, dst_v, src_rests, dst_all = (None, None, [], [])
                if len(hi_rests) >= 2 and len(lo_rests) == 0:
                    src_v, dst_v, src_rests, dst_all = v_hi, v_lo, hi_rests, lo_all
                elif len(lo_rests) >= 2 and len(hi_rests) == 0:
                    src_v, dst_v, src_rests, dst_all = v_lo, v_hi, lo_rests, hi_all

                if src_v is not None and dst_all:
                    dst_notes = [a for a in dst_all if a.get("kind") == "note" and not a.get("grace")]
                    dst_onsets = sorted(
                        [a for a in dst_notes if not a.get("chord")],
                        key=lambda x: float(x.get("cx_clean") or 0.0),
                    )
                    dst_xs = [float(a.get("cx_clean") or 0.0) for a in dst_onsets]
                    gap_rests = sorted(
                        [
                            r for r in src_rests
                            if dst_xs and min(abs(float(r.get("cx_clean") or 0.0) - nx) for nx in dst_xs) >= 0.90 * sp_s
                        ],
                        key=lambda x: float(x.get("cx_clean") or 0.0),
                    )
                    if gap_rests and dst_onsets:
                        q_dst = sum(_poly_anchor_q(a) for a in dst_all)
                        q_gaps = sum(_poly_anchor_q(r) for r in gap_rests)
                        cloned_rests = False
                        # Case B1 (checked first): Strict 1-to-1 alternating shared rests + single-flag chord dyads
                        # (e.g. R/16 + 16th dyad where Copista misread a few 16th flags as eighth -> exact bar_q!)
                        if len(gap_rests) == len(dst_onsets) >= 4:
                            r_durs = {round(_poly_anchor_q(r), 4) for r in gap_rests}
                            strictly_alt = all(
                                float(gap_rests[k].get("cx_clean") or 0.0) < float(dst_onsets[k].get("cx_clean") or 0.0)
                                and (k + 1 >= len(gap_rests) or float(dst_onsets[k].get("cx_clean") or 0.0) < float(gap_rests[k + 1].get("cx_clean") or 0.0))
                                for k in range(len(gap_rests))
                            )
                            if len(r_durs) == 1 and strictly_alt:
                                d_r = next(iter(r_durs))
                                d_need = (bar_q / float(len(dst_onsets))) - d_r
                                tgt_type = next((tp for qv, tp in _POLY_Q_TO_TYPE if abs(qv - d_need) < 1e-4), None)
                                flag_set = {"32nd", "16th", "eighth"}
                                if tgt_type in flag_set:
                                    cur_types = [str(o.get("type_draft") or "").lower() for o in dst_onsets]
                                    all_flagged = all(tp in flag_set for tp in cur_types)
                                    n_match = sum(1 for tp in cur_types if tp == tgt_type)
                                    if all_flagged and n_match >= max(2, int(math.ceil(0.30 * len(dst_onsets)))):
                                        for r in gap_rests:
                                            r_copy = dict(r)
                                            r_copy["voice"] = dst_v
                                            r_copy["anchor_id"] = None
                                            out.append(r_copy)
                                            st_items.append(r_copy)
                                        for a in dst_notes:
                                            if str(a.get("type_draft") or "").lower() in flag_set and int(a.get("dots") or 0) == 0:
                                                a["type_draft"] = tgt_type
                                        cloned_rests = True
                        # Case B2: General under-budget shared rest fill
                        if (
                            not cloned_rests
                            and q_dst < bar_q - 0.15
                            and (q_dst + q_gaps) <= bar_q + 0.30
                            and abs((q_dst + q_gaps) - bar_q) < abs(q_dst - bar_q) - 0.15
                        ):
                            for r in gap_rests:
                                r_copy = dict(r)
                                r_copy["voice"] = dst_v
                                r_copy["anchor_id"] = None
                                out.append(r_copy)
                                st_items.append(r_copy)
                            cloned_rests = True
                        if cloned_rests:
                            out.sort(key=lambda x: (int(x.get("staff") or 1), int(x.get("voice") or 1), float(x.get("cx_clean") or 0.0), 1 if x.get("chord") else 0, -float(x.get("cy_clean") or 0.0)))

        # --- Step C: Over-budget local pixel 3-beam (32nd) upgrade ---
        if not is_unmeasured and bar_q is not None and bar_q > 0.0 and clean_gray is not None:
            y0_s = float(sm_s.get("y0_clean") or 0.0)
            y1_s = float(sm_s.get("y1_clean") or (y0_s + 4.0 * sp_s))
            for vc_c in sorted({int(a.get("voice") or 1) for a in out if int(a.get("staff") or 1) == st_i}):
                vc_items = sorted(
                    [a for a in out if int(a.get("staff") or 1) == st_i and int(a.get("voice") or 1) == vc_c],
                    key=lambda x: (float(x.get("cx_clean") or 0.0), -float(x.get("cy_clean") or 0.0)),
                )
                q_vc = sum(_poly_anchor_q(a) for a in vc_items)
                if q_vc <= bar_q + 0.20:
                    continue
                # Find contiguous runs of non-chord, non-grace, undotted 16th notes without intervening rests
                to_upgrade_ids: set[int] = set()
                non_ch = [a for a in vc_items if not a.get("chord") and not a.get("grace")]
                for idx_n in range(len(non_ch) - 1):
                    a_l, a_r = non_ch[idx_n], non_ch[idx_n + 1]
                    if a_l.get("kind") != "note" or a_r.get("kind") != "note":
                        continue
                    if str(a_l.get("type_draft") or "").lower() != "16th" or str(a_r.get("type_draft") or "").lower() != "16th":
                        continue
                    if int(a_l.get("dots") or 0) > 0 or int(a_r.get("dots") or 0) > 0:
                        continue
                    dx_p = float(a_r.get("cx_clean") or 0.0) - float(a_l.get("cx_clean") or 0.0)
                    if not (0.6 * sp_s <= dx_p <= 5.5 * sp_s):
                        continue
                    bh_sp, _ = measure_beam_stack_sp_on_gray(clean_gray, a_l, a_r, y0_s, y1_s, sp_s)
                    if bh_sp >= 1.80:
                        to_upgrade_ids.add(id(a_l))
                        to_upgrade_ids.add(id(a_r))
                if to_upgrade_ids:
                    q_drop = 0.125 * len(to_upgrade_ids)
                    q_new = q_vc - q_drop
                    if (
                        q_new >= bar_q - 0.25
                        and abs(q_new - bar_q) <= max(0.75, 0.20 * bar_q)
                        and abs(q_new - bar_q) <= abs(q_vc - bar_q) - 0.20
                    ):
                        up_xs = [float(a.get("cx_clean") or 0.0) for a in vc_items if id(a) in to_upgrade_ids]
                        for a in vc_items:
                            if id(a) in to_upgrade_ids or (
                                a.get("chord")
                                and str(a.get("type_draft") or "").lower() == "16th"
                                and any(abs(float(a.get("cx_clean") or 0.0) - ux) <= 0.6 * sp_s for ux in up_xs)
                            ):
                                a["type_draft"] = "32nd"

        # --- Step G: Single-outlier beamed-run duration cleanup (e.g. 31x 32nd + 1 stray quarter/16th = 4.00q) ---
        if not is_unmeasured and bar_q is not None and bar_q > 0.0:
            for vc_g in sorted({int(a.get("voice") or 1) for a in out if int(a.get("staff") or 1) == st_i}):
                v_all_g = [a for a in out if int(a.get("staff") or 1) == st_i and int(a.get("voice") or 1) == vc_g]
                if any(a.get("kind") == "rest" for a in v_all_g):
                    continue
                onsets_g = [a for a in v_all_g if a.get("kind") == "note" and not a.get("chord") and not a.get("grace")]
                if len(onsets_g) < 12:
                    continue
                q_old_g = sum(_poly_anchor_q(a) for a in onsets_g)
                if abs(q_old_g - bar_q) <= 0.015:
                    continue
                t_counts_g: dict[str, int] = {}
                for ag in onsets_g:
                    if int(ag.get("dots") or 0) == 0:
                        td_g = str(ag.get("type_draft") or "").lower()
                        t_counts_g[td_g] = t_counts_g.get(td_g, 0) + 1
                if not t_counts_g:
                    continue
                dom_t, dom_c = max(t_counts_g.items(), key=lambda kv: kv[1])
                _dq_g = {"32nd": 0.125, "16th": 0.25}
                if dom_t in _dq_g and dom_c >= max(11, len(onsets_g) - 2):
                    if abs(len(onsets_g) * _dq_g[dom_t] - bar_q) <= 0.01:
                        outliers_g = [ag for ag in onsets_g if str(ag.get("type_draft") or "").lower() != dom_t and int(ag.get("dots") or 0) == 0]
                        if 1 <= len(outliers_g) <= 2 and all(str(ag.get("type_draft") or "").lower() in ("quarter", "eighth", "16th", "64th") for ag in outliers_g):
                            out_xs_g = [float(ag.get("cx_clean") or 0.0) for ag in outliers_g]
                            for ag in v_all_g:
                                if ag in outliers_g or (ag.get("chord") and any(abs(float(ag.get("cx_clean") or 0.0) - ox) <= 0.6 * sp_s for ox in out_xs_g)):
                                    ag["type_draft"] = dom_t

        # --- Step G2: Repeating `rest_16th + 3×32nd` (or `rest_8th + 3×16th`) misread-rest fix ---
        # Copista frequently misreads a 3-flag 32nd rest (0.125q) immediately preceding 3 beamed 32nd notes
        # (0.375q) as a 2-flag 16th rest (0.25q), turning exact half-beats (0.50q) into impossible 0.625q!
        # Only triggers when >=2 such groups appear in the same voice AND fixing them strictly moves total_q closer to bar_q.
        if bar_q is not None and not is_unmeasured:
            for vc_r2 in sorted({int(a.get("voice") or 1) for a in out if int(a.get("staff") or 1) == st_i}):
                v_seq_r2 = [
                    a for a in out
                    if int(a.get("staff") or 1) == st_i
                    and int(a.get("voice") or 1) == vc_r2
                    and not a.get("chord")
                    and not a.get("grace")
                ]
                v_seq_r2.sort(key=lambda x: float(x.get("cx_clean") or 0.0))
                if len(v_seq_r2) < 8:
                    continue
                for _wrong_r, _fix_r, _trip_n in (("16th", "32nd", "32nd"), ("eighth", "16th", "16th")):
                    _hit_rests: list[dict[str, Any]] = []
                    for _ri in range(len(v_seq_r2) - 3):
                        _a0 = v_seq_r2[_ri]
                        if (
                            _a0.get("kind") == "rest"
                            and str(_a0.get("type_draft") or "").lower() == _wrong_r
                            and int(_a0.get("dots") or 0) == 0
                            and not _a0.get("tuplet_draft")
                        ):
                            _next3 = v_seq_r2[_ri + 1 : _ri + 4]
                            if all(
                                _nx.get("kind") == "note"
                                and str(_nx.get("type_draft") or "").lower() == _trip_n
                                and int(_nx.get("dots") or 0) == 0
                                and not _nx.get("tuplet_draft")
                                for _nx in _next3
                            ):
                                _hit_rests.append(_a0)
                    if len(_hit_rests) >= 2:
                        _q_cur_r2 = sum(_a_q(x) for x in v_seq_r2)
                        _dq_fix = len(_hit_rests) * (float(_DUR_Q_MAP[_wrong_r]) - float(_DUR_Q_MAP[_fix_r]))
                        _q_new_r2 = _q_cur_r2 - _dq_fix
                        if abs(_q_new_r2 - bar_q) + 0.05 < abs(_q_cur_r2 - bar_q):
                            for _hr in _hit_rests:
                                _hr["type_draft"] = _fix_r

        # --- Step D: Universal chord-cluster cx_clean root snapping (ALL voices, incl. 1-voice staves) ---
        # Copista chord tones often have cx_clean 0.2-0.5px smaller than their root; snap every chord
        # cluster's members to the root's cx_clean so downstream sorting (text draft & JSON skeleton)
        # NEVER sorts chord:true notes ahead of their own root and onto the preceding note!
        for vc_d in sorted({int(a.get("voice") or 1) for a in out if int(a.get("staff") or 1) == st_i}):
            v_notes_d = [
                a for a in out
                if int(a.get("staff") or 1) == st_i
                and int(a.get("voice") or 1) == vc_d
                and a.get("kind") == "note"
                and not a.get("grace")
            ]
            v_notes_d.sort(key=lambda x: (float(x.get("cx_clean") or 0.0), -float(x.get("cy_clean") or 0.0)))
            cl_d: list[dict[str, Any]] = []
            cls_d: list[list[dict[str, Any]]] = []
            for a_d in v_notes_d:
                if cl_d and abs(float(a_d.get("cx_clean") or 0.0) - float(cl_d[0].get("cx_clean") or 0.0)) <= 0.55 * sp_s:
                    cl_d.append(a_d)
                else:
                    if cl_d:
                        cls_d.append(cl_d)
                    cl_d = [a_d]
            if cl_d:
                cls_d.append(cl_d)
            for cl in cls_d:
                if len(cl) < 2 or not any(x.get("chord") for x in cl):
                    continue
                roots = [x for x in cl if not x.get("chord")]
                root_x = roots[0] if roots else max(cl, key=lambda x: float(x.get("cy_clean") or 0.0))
                root_cx = root_x.get("cx_clean")
                for x in cl:
                    x["cx_clean"] = root_cx
                    x["chord"] = (x is not root_x)

    out.sort(key=lambda x: (int(x.get("staff") or 1), int(x.get("voice") or 1), float(x.get("cx_clean") or 0.0), 1 if x.get("chord") else 0, -float(x.get("cy_clean") or 0.0)))
    return out


def _format_copista_skeleton_lines(
    gms: list[int],
    m_anchors: dict[int, list[dict[str, Any]]],
    *,
    n_staves: int = 1,
    mask_accid_gms: set[int] | None = None,
) -> list[str]:
    """Build compact per-bar Copista-28m skeleton lines (#id pitch/dur~tie) for WorkBuddy patch mode.
    For multi-staff or multi-voice bars (e.g. Piano grand staves), groups anchors by (staff, voice)
    with stem direction (↑/↓) so weak models don't have to untangle 4 voices from a flat list.
    For dense-accidental measures in `mask_accid_gms`, masks Copista's ordinary single-accidental guesses
    (Eb5 -> E?5) while highlighting detected/suspected double accidentals (bb/##) to break anchoring."""
    _STEM_ARROW = {"up": "↑", "down": "↓"}
    masked_set = mask_accid_gms or set()

    def _fmt_tok(a: dict[str, Any], *, show_staff_prefix: bool, show_stem: bool, mask_acc: bool) -> str:
        aid = a.get("anchor_id")
        st_i = int(a.get("staff") or 1)
        k = a.get("kind") or "note"
        d_code = DUR_ABBREV.get(str(a.get("type_draft") or ""), str(a.get("type_draft") or "?"))
        dots = "." * int(a.get("dots") or 0)
        gr = "gr:" if a.get("grace") else ""
        ch = "+" if a.get("chord") else ""
        st_pref = f"S{st_i}." if (show_staff_prefix and st_i > 1) else ""
        ties_l = [str(t).strip().lower() for t in (a.get("ties_draft") or []) if str(t).strip()]
        tie_s = f"~tie({'/'.join(ties_l)})" if ties_l else ""
        stem_s = _STEM_ARROW.get(str(a.get("stem") or "").strip().lower(), "") if show_stem else ""
        if k == "rest":
            return f"{st_pref}R/{d_code}{dots}"
        p_str = str(a.get("pitch_draft") or "?")
        acc_d = str(a.get("accidental_draft") or "")
        da_sus = str(a.get("double_accid_suspect") or "")
        if acc_d == "flat-flat":
            acc_s = "(重降bb!)"
        elif acc_d == "double-sharp":
            acc_s = "(重升×!)"
        elif mask_acc:
            m_p = re.fullmatch(r"([A-G])([#b]*)(-?\d+)", p_str)
            if m_p:
                p_str = f"{m_p.group(1)}?{m_p.group(3)}"
            acc_s = "(疑似重降bb!)" if da_sus == "flat-flat" else ("(疑似重升×!)" if da_sus == "double-sharp" else "")
        else:
            acc_s = f"({acc_d})" if acc_d else ("(疑似重降bb!)" if da_sus == "flat-flat" else "")
        return f"#{aid}:{st_pref}{ch}{gr}{p_str}{acc_s}/{d_code}{dots}{stem_s}{tie_s}"

    out: list[str] = []
    for gm in gms:
        ancs = m_anchors.get(gm) or []
        if not ancs:
            out.append(f"  M{gm}: (Copista未检出音符，请直接看图确认是否全小节休止或漏检)")
            continue
        is_masked = gm in masked_set
        mask_note = "，临时记号已打码(?)，请看原图/微距图实读升降/重降bb/还原♮" if is_masked else ""
        by_sv: dict[tuple[int, int], list[dict[str, Any]]] = {}
        for a in ancs:
            sv = (int(a.get("staff") or 1), int(a.get("voice") or 1))
            by_sv.setdefault(sv, []).append(a)
        if n_staves >= 2 or len(by_sv) > 1:
            out.append(f"  M{gm} ({len(ancs)}项, 按谱表/声部预分组，跨谱表符杠请合并回同一voice{mask_note}):")
            for (st_i, vc_i), items in sorted(by_sv.items()):
                toks = [_fmt_tok(a, show_staff_prefix=False, show_stem=True, mask_acc=is_masked) for a in items]
                out.append(f"    S{st_i} v{vc_i}: " + " ".join(toks))
        else:
            toks = [_fmt_tok(a, show_staff_prefix=True, show_stem=False, mask_acc=is_masked) for a in ancs]
            out.append(f"  M{gm} ({len(ancs)}项{mask_note}): " + " ".join(toks))
    return out


def _build_copista_editable_json_skeleton(
    gms: list[int],
    wm: dict[str, Any],
    m_anchors: dict[int, list[dict[str, Any]]],
    entry_state: dict[str, Any],
    density_by_gm: dict[int, dict[str, Any]] | None = None,
    *,
    locked_time_sig: str | None = None,
    staves_matched: list[dict[str, Any]] | None = None,
    meter_map: dict[int, str] | None = None,
) -> str | None:
    """For dense WorkBuddy measures (note_count >= 10, sub16 >= 3, or voices >= 3),
    build a ready-to-edit compact JSON skeleton from Copista's detected noteheads so
    weak models edit pitches/durations/tuplets/marks IN PLACE instead of dropping notes
    when typing from scratch.
    Also:
    - Pre-populates Step 4a mid-bar clef changes (`clef_events`) directly as `clef_before` on the exact anchor event;
    - Auto-interleaves disjoint alternating cross-staff grand-staff measures (e.g. Ravel cadenza waterfalls)
      into a single chronological cross-staff `voice: 1` (preserving each note's `staff: 1/2`)."""
    if not gms:
        return None
    d_map = density_by_gm or {}
    is_dense_win = False
    for gm in gms:
        dm = d_map.get(gm) or {}
        ancs = [a for a in (m_anchors.get(gm) or []) if a.get("kind") == "note"]
        if (
            len(ancs) >= 10
            or int(dm.get("note_count") or 0) >= 10
            or int(dm.get("sub16_count") or 0) >= 3
            or int(dm.get("sub32_count") or 0) >= 1
            or int(dm.get("voice_count") or 0) >= 3
        ):
            is_dense_win = True
            break
    if not is_dense_win:
        return None

    # Build mid-bar clef lookup from Step 4a staves_matched[].clef_events
    # Collect surviving non-rest anchor_ids per measure so if Step E deleted a bogus rest
    # that a clef_event was anchored to (e.g. M1 F4 clef on deleted #46), we resolve it UP FRONT
    # across ALL voices on that staff to the chronologically earliest surviving note with cx >= cx_clef!
    surviving_note_aids_by_gm: dict[int, set[int]] = {}
    surviving_notes_by_gm_st: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for gm_s, ancs_s in m_anchors.items():
        surviving_note_aids_by_gm[gm_s] = set()
        for a in ancs_s:
            if str(a.get("kind") or "note") == "note" and not a.get("chord") and not a.get("grace"):
                if a.get("anchor_id") is not None:
                    surviving_note_aids_by_gm[gm_s].add(int(a["anchor_id"]))
                surviving_notes_by_gm_st.setdefault((gm_s, int(a.get("staff") or 1)), []).append(a)
    for _gk in surviving_notes_by_gm_st:
        surviving_notes_by_gm_st[_gk].sort(key=lambda x: float(x.get("cx_clean") or 0.0))

    mid_clef_by_gm_aid: dict[tuple[int, int], str] = {}
    mid_clef_fallback: dict[tuple[int, int], list[tuple[float, str]]] = {}
    avg_sp_sk = 10.0
    if staves_matched:
        _sps_sk = [float(s.get("sp") or 0.0) for s in staves_matched if isinstance(s, dict) and float(s.get("sp") or 0.0) > 0.0]
        if _sps_sk:
            avg_sp_sk = sum(_sps_sk) / len(_sps_sk)
        for sm in staves_matched:
            if not isinstance(sm, dict):
                continue
            st_sm = int(sm.get("staff_local_idx") or 1)
            for ce in (sm.get("clef_events") or []):
                if not isinstance(ce, dict) or (ce.get("is_bar_start") and not ce.get("courtesy_from_prev_bar")) or not ce.get("clef"):
                    continue
                ce_gm = int(ce.get("global_m") or 0)
                ce_cl = str(ce["clef"]).strip()
                if ce_gm <= 0 or not ce_cl:
                    continue
                bef_aid = ce.get("before_anchor_id")
                if bef_aid is not None and int(bef_aid) in surviving_note_aids_by_gm.get(ce_gm, set()):
                    mid_clef_by_gm_aid[(ce_gm, int(bef_aid))] = ce_cl
                else:
                    fb_cx = float(ce.get("cx_clean") or 0.0)
                    cand_notes = surviving_notes_by_gm_st.get((ce_gm, st_sm)) or []
                    hit_a = next(
                        (
                            a for a in cand_notes
                            if float(a.get("cx_clean") or 0.0) >= fb_cx - 0.5 * avg_sp_sk
                            and a.get("anchor_id") is not None
                            and (ce_gm, int(a["anchor_id"])) not in mid_clef_by_gm_aid
                        ),
                        None,
                    )
                    if hit_a is not None:
                        mid_clef_by_gm_aid[(ce_gm, int(hit_a["anchor_id"]))] = ce_cl
                    else:
                        mid_clef_fallback.setdefault((ce_gm, st_sm), []).append((fb_cx, ce_cl))
        for _fk in mid_clef_fallback:
            mid_clef_fallback[_fk].sort(key=lambda t: t[0])

    def _anchor_to_ev(a: dict[str, Any], def_staff: int, gm_cur: int, consumed_fb: set[tuple[int, int, int]]) -> dict[str, Any]:
        k = str(a.get("kind") or "note")
        s_i = int(a.get("staff") or def_staff)
        t_d = str(a.get("type_draft") or "quarter")
        dots_i = int(a.get("dots") or 0)
        if k == "rest":
            ev: dict[str, Any] = {"kind": "rest", "staff": s_i, "type": t_d}
            if dots_i > 0:
                ev["dots"] = dots_i
        else:
            ev = {
                "kind": "note",
                "staff": s_i,
                "pitch": str(a.get("pitch_draft") or "C4"),
                "type": t_d,
            }
            if dots_i > 0:
                ev["dots"] = dots_i
            acc_d = str(a.get("accidental_draft") or "").strip()
            if acc_d:
                ev["accidental"] = acc_d
            if a.get("chord"):
                ev["chord"] = True
            if a.get("grace"):
                ev["grace"] = True
            tup_d = a.get("tuplet_draft")
            if isinstance(tup_d, dict) and tup_d.get("actual") and tup_d.get("normal"):
                ev["tuplet"] = {"actual": int(tup_d["actual"]), "normal": int(tup_d["normal"])}
            ties_d = [str(t).strip().lower() for t in (a.get("ties_draft") or []) if str(t).strip()]
            if ties_d:
                ev["ties"] = ties_d
        # Attach pre-detected Step 4a mid-bar clef_before onto the exact first anchor after the clef
        if not ev.get("chord"):
            aid_v = a.get("anchor_id")
            if aid_v is not None and (gm_cur, int(aid_v)) in mid_clef_by_gm_aid:
                ev["clef_before"] = mid_clef_by_gm_aid[(gm_cur, int(aid_v))]
            elif k == "note" and not ev.get("grace") and (gm_cur, s_i) in mid_clef_fallback:
                cx_v = float(a.get("cx_clean") or 0.0)
                for fb_i, (fb_cx, fb_cl) in enumerate(mid_clef_fallback[(gm_cur, s_i)]):
                    if (gm_cur, s_i, fb_i) not in consumed_fb and cx_v >= fb_cx - 0.5 * avg_sp_sk:
                        ev["clef_before"] = fb_cl
                        consumed_fb.add((gm_cur, s_i, fb_i))
                        break
        return ev

    def _should_interleave_cross_staff(ancs_bar: list[dict[str, Any]], is_unm: bool, ts_str: str) -> bool:
        """Detect strictly alternating cross-staff grand-staff measures (e.g. Ravel cadenza waterfalls)
        so S1 + S2 anchors interleave chronologically into ONE cross-staff voice:1 instead of piling LH up at tick 0."""
        if not ancs_bar:
            return False
        if any(str(a.get("kind") or "note") == "rest" for a in ancs_bar):
            return False
        notes_ng = [a for a in ancs_bar if str(a.get("kind") or "note") == "note" and not a.get("grace")]
        staves_here = sorted({int(a.get("staff") or 1) for a in notes_ng})
        if len(staves_here) < 2:
            return False

        def _onsets_for_st(st_n: int) -> list[float]:
            xs = sorted(float(a.get("cx_clean") or 0.0) for a in notes_ng if int(a.get("staff") or 1) == st_n)
            out_x: list[float] = []
            for x in xs:
                if not out_x or x - out_x[-1] > 0.6 * avg_sp_sk:
                    out_x.append(x)
            return out_x

        o1, o2 = _onsets_for_st(staves_here[0]), _onsets_for_st(staves_here[1])
        if len(o1) < 2 or len(o2) < 2:
            return False
        shorter, longer = (o2, o1) if len(o2) <= len(o1) else (o1, o2)
        ov_cnt = sum(1 for x in shorter if any(abs(x - y) <= 0.9 * avg_sp_sk for y in longer))
        if (ov_cnt / float(len(shorter))) > 0.15:
            return False
        if is_unm:
            return True
        # For measured bars, interleave ONLY if neither hand fills the bar alone while their sum DOES fill it
        q_by_st: dict[int, float] = {}
        for a in notes_ng:
            if a.get("chord"):
                continue
            si = int(a.get("staff") or 1)
            dq = _DUR_Q_MAP.get(str(a.get("type_draft") or "").lower(), 0.25)
            if int(a.get("dots") or 0) == 1:
                dq *= 1.5
            q_by_st[si] = q_by_st.get(si, 0.0) + dq
        q1, q2 = q_by_st.get(staves_here[0], 0.0), q_by_st.get(staves_here[1], 0.0)
        p_ts = _parse_meter_fraction(ts_str)
        ts_q = float(p_ts[2]) if p_ts else 4.0
        return max(q1, q2) < ts_q * 0.85 and abs((q1 + q2) - ts_q) <= 0.50

    bis_by_gm = {
        int(mw["global_m"]): int(mw.get("bar_in_system") or (idx + 1))
        for idx, mw in enumerate(wm.get("measures_in_window") or [])
        if mw.get("global_m") is not None
    }
    ts_default = str(locked_time_sig or entry_state.get("time_sig") or "4/4").strip()
    sk_measures: list[dict[str, Any]] = []
    consumed_fb: set[tuple[int, int, int]] = set()
    for gm in gms:
        ancs = m_anchors.get(gm) or []
        mm_ts = (meter_map or {}).get(gm)
        is_unm_bar = (str(mm_ts or "").strip().lower() == "unmeasured") or (ts_default.lower() == "unmeasured")
        eff_ts_bar = ts_default if (not mm_ts or mm_ts == "unmeasured") else str(mm_ts)
        if eff_ts_bar.lower() == "unmeasured":
            eff_ts_bar = str(entry_state.get("time_sig") or "4/4").strip()

        by_v: dict[int, list[dict[str, Any]]] = {}
        voices_out: list[dict[str, Any]] = []
        if _should_interleave_cross_staff(ancs, is_unm_bar, eff_ts_bar):
            # Cluster simultaneous chord tones WITHIN each staff first, then interleave clusters by cx_clean!
            clusters_cs: list[tuple[float, int, list[dict[str, Any]]]] = []
            by_st_tmp: dict[int, list[dict[str, Any]]] = {}
            for a in ancs:
                by_st_tmp.setdefault(int(a.get("staff") or 1), []).append(a)
            for st_k_cs, st_items in sorted(by_st_tmp.items()):
                st_items_s = sorted(st_items, key=lambda x: (float(x.get("cx_clean") or 0.0), -float(x.get("cy_clean") or 0.0)))
                cur_cl: list[dict[str, Any]] = []
                for a in st_items_s:
                    if (
                        cur_cl
                        and not a.get("grace")
                        and not cur_cl[0].get("grace")
                        and (bool(a.get("chord")) or abs(float(a.get("cx_clean") or 0.0) - float(cur_cl[0].get("cx_clean") or 0.0)) <= 0.6 * avg_sp_sk)
                    ):
                        cur_cl.append(a)
                    else:
                        if cur_cl:
                            clusters_cs.append((float(cur_cl[0].get("cx_clean") or 0.0), st_k_cs, cur_cl))
                        cur_cl = [a]
                if cur_cl:
                    clusters_cs.append((float(cur_cl[0].get("cx_clean") or 0.0), st_k_cs, cur_cl))
            clusters_cs.sort(key=lambda t: (t[0], -t[1]))
            interleaved_ancs: list[dict[str, Any]] = []
            evs_cs: list[dict[str, Any]] = []
            for _cx_c, _st_c, cl in clusters_cs:
                # Bottom-to-top pitch order inside each chord cluster; chord=False on root, True on rest
                cl.sort(key=lambda x: -float(x.get("cy_clean") or 0.0))
                for idx_c, a in enumerate(cl):
                    a_copy = dict(a)
                    a_copy["chord"] = (idx_c > 0)
                    interleaved_ancs.append(a_copy)
                    evs_cs.append(_anchor_to_ev(a_copy, _st_c, gm, consumed_fb))
            by_v[1] = interleaved_ancs
            voices_out.append({"voice": 1, "default_staff": 1, "events": evs_cs})
        else:
            for a in ancs:
                vc = int(a.get("voice") or 1)
                by_v.setdefault(vc, []).append(a)
            for vc in sorted(by_v):
                items = sorted(
                    by_v[vc],
                    key=lambda x: (
                        round(float(x.get("cx_clean") or 0.0), 1),
                        0 if x.get("kind") == "rest" else 1,
                        0 if not x.get("chord") else 1,
                        -float(x.get("cy_clean") or 0.0),
                    ),
                )
                by_v[vc] = items
                st_counts: dict[int, int] = {}
                for a in items:
                    s_i = int(a.get("staff") or 1)
                    st_counts[s_i] = st_counts.get(s_i, 0) + 1
                def_staff = max(st_counts.items(), key=lambda kv: kv[1])[0] if st_counts else 1
                evs = [_anchor_to_ev(a, def_staff, gm, consumed_fb) for a in items]
                # Sanitize orphan leading chord flags (never allow chord:true at index 0 or right after a rest)
                prev_is_note_ev = False
                for ev in evs:
                    if ev.get("kind") == "note":
                        if ev.get("chord") and not prev_is_note_ev:
                            ev.pop("chord", None)
                        prev_is_note_ev = True
                    else:
                        prev_is_note_ev = False
                voices_out.append({"voice": vc, "default_staff": def_staff, "events": evs})

        # Strictly gated shared-notehead upper-melody derivation from Copista's `stem_dir == "both"`:
        # When staff=1 has a single fast subdivision voice (>=12 notes, >=70% 16th/32nd/64th) whose beat
        # total matches bar_q AND >=3 notes carry `stem_both=True` at rhythmically valid positions,
        # split out the shared-notehead top melody as voice=1 (stem="up") and keep the fast accompaniment
        # as voice=2 (stem="down"). Zero false splits on normal scores (requires >=3 grouped hits + exact bar_q math).
        _st1_vos = [vo for vo in voices_out if int(vo.get("default_staff") or 1) == 1]
        if not is_unm_bar and len(_st1_vos) == 1:
            _p_bar = _parse_meter_fraction(eff_ts_bar)
            _bar_q_sb = float(_p_bar[2]) if _p_bar else 0.0
            _vo_f = _st1_vos[0]
            _vid_f = int(_vo_f.get("voice") or 1)
            _evs_f = _vo_f.get("events") or []
            _ancs_f = by_v.get(_vid_f) or []
            if _bar_q_sb > 0.0 and len(_evs_f) == len(_ancs_f):
                def _ev_q_sb(ev_x: dict[str, Any]) -> float:
                    q_v = float(_DUR_Q_MAP.get(str(ev_x.get("type") or "").lower(), 0.25))
                    d_n = int(ev_x.get("dots") or 0)
                    if d_n == 1:
                        q_v *= 1.5
                    elif d_n == 2:
                        q_v *= 1.75
                    tp_x = ev_x.get("tuplet")
                    if isinstance(tp_x, dict) and int(tp_x.get("actual") or 0) > 0 and int(tp_x.get("normal") or 0) > 0:
                        q_v *= float(tp_x["normal"]) / float(tp_x["actual"])
                    return q_v

                _non_ch_notes = 0
                _fast_notes = 0
                _cur_t = 0.0
                _both_slots: list[tuple[float, float, dict[str, Any], dict[str, Any]]] = []
                for _ev_i, _anc_i in zip(_evs_f, _ancs_f):
                    if _ev_i.get("grace") or _ev_i.get("chord"):
                        continue
                    _dq_i = _ev_q_sb(_ev_i)
                    if _ev_i.get("kind") == "note":
                        _non_ch_notes += 1
                        if str(_ev_i.get("type") or "").lower() in ("16th", "32nd", "64th"):
                            _fast_notes += 1
                        if _anc_i.get("stem_both"):
                            if not _both_slots or abs(_cur_t - _both_slots[-1][0]) > 0.015:
                                _both_slots.append((_cur_t, _dq_i, _ev_i, _anc_i))
                    _cur_t += _dq_i

                if (
                    _non_ch_notes >= 12
                    and _fast_notes >= int(0.70 * _non_ch_notes)
                    and abs(_cur_t - _bar_q_sb) <= 0.15
                    and len(_both_slots) >= 3
                ):
                    _CLEAN_NOTE_Q = (
                        (1.5, "quarter", 1),
                        (1.0, "quarter", 0),
                        (0.75, "eighth", 1),
                        (0.5, "eighth", 0),
                        (0.375, "16th", 1),
                        (0.25, "16th", 0),
                    )
                    _CLEAN_REST_Q = (
                        (4.0, "whole", 0),
                        (3.0, "half", 1),
                        (2.0, "half", 0),
                        (1.5, "quarter", 1),
                        (1.0, "quarter", 0),
                        (0.75, "eighth", 1),
                        (0.5, "eighth", 0),
                        (0.25, "16th", 0),
                    )

                    def _decomp_rests_sb(rem_q: float) -> list[dict[str, Any]] | None:
                        rem = float(rem_q)
                        out_r: list[dict[str, Any]] = []
                        while rem > 0.015:
                            hit_r = next((cr for cr in _CLEAN_REST_Q if cr[0] <= rem + 0.015), None)
                            if hit_r is None:
                                return None
                            r_ev: dict[str, Any] = {"kind": "rest", "staff": 1, "type": hit_r[1]}
                            if hit_r[2] > 0:
                                r_ev["dots"] = hit_r[2]
                            out_r.append(r_ev)
                            rem -= hit_r[0]
                        return out_r if abs(rem) <= 0.015 else None

                    _v1_evs: list[dict[str, Any]] = []
                    _v1_ancs: list[dict[str, Any]] = []
                    _split_ok = True
                    _lead_q = _both_slots[0][0]
                    if _lead_q > 0.015:
                        _lr = _decomp_rests_sb(_lead_q)
                        if _lr is None:
                            _split_ok = False
                        else:
                            for _re in _lr:
                                _v1_evs.append(_re)
                                _v1_ancs.append({"kind": "rest", "staff": 1, "cx_clean": 0.0, "cy_clean": 0.0})

                    if _split_ok:
                        for _bi, (_bt, _bd_fast, _bev, _banc) in enumerate(_both_slots):
                            _next_t = _both_slots[_bi + 1][0] if _bi + 1 < len(_both_slots) else _bar_q_sb
                            _span_q = _next_t - _bt
                            if _span_q < 2.0 * _bd_fast - 0.015:
                                _split_ok = False
                                break
                            # Filled shared notehead cannot exceed quarter/dotted-quarter; split longer spans into note + rest
                            _exact_n = next((cn for cn in _CLEAN_NOTE_Q if abs(cn[0] - _span_q) <= 0.015), None)
                            _rem_after = 0.0
                            if _exact_n is not None:
                                _pick_n = _exact_n
                            elif _span_q > 1.505:
                                _pick_n = (1.0, "quarter", 0)
                                _rem_after = _span_q - 1.0
                            else:
                                _pick_n = next((cn for cn in _CLEAN_NOTE_Q if cn[0] < _span_q - 0.015 and cn[0] >= 2.0 * _bd_fast - 0.015), None)
                                if _pick_n is None:
                                    _split_ok = False
                                    break
                                _rem_after = _span_q - _pick_n[0]
                            _n1: dict[str, Any] = {
                                "kind": "note",
                                "staff": 1,
                                "pitch": str(_bev.get("pitch") or "C4"),
                                "type": _pick_n[1],
                                "stem": "up",
                            }
                            if _pick_n[2] > 0:
                                _n1["dots"] = _pick_n[2]
                            _v1_evs.append(_n1)
                            _v1_ancs.append(dict(_banc))
                            if _rem_after > 0.015:
                                _tr = _decomp_rests_sb(_rem_after)
                                if _tr is None:
                                    _split_ok = False
                                    break
                                for _re in _tr:
                                    _v1_evs.append(_re)
                                    _v1_ancs.append({"kind": "rest", "staff": 1, "cx_clean": float(_banc.get("cx_clean") or 0.0), "cy_clean": float(_banc.get("cy_clean") or 0.0)})

                    if _split_ok and _v1_evs:
                        _tot_v1_q = sum(_ev_q_sb(e) for e in _v1_evs)
                        if abs(_tot_v1_q - _bar_q_sb) <= 0.02:
                            # Demote fast accompaniment voice to voice=2 (stem="down"), insert derived melody as voice=1 (stem="up")
                            for _ev_dn in _evs_f:
                                if _ev_dn.get("kind") == "note":
                                    _ev_dn["stem"] = "down"
                            _vo_f["voice"] = 2
                            by_v[2] = _ancs_f
                            by_v[1] = _v1_ancs
                            voices_out.insert(0, {"voice": 1, "default_staff": 1, "events": _v1_evs})
        # Pre-populate high-confidence Copista dynamics (conf >= 0.65) onto nearest onset note in skeleton
        # so weak models verify/keep printed mp/pp/p/f in place instead of dropping them on dense 24-48 note bars!
        # Prefer composite dynamics (mp/mf/pp/ff/fp/sfz) over overlapping single-letter constituents (p/f) at the same x/y!
        dm_sk = d_map.get(gm) or {}
        raw_dyns_sk = [
            dict(dd) for dd in (dm_sk.get("det_dynamics") or [])
            if isinstance(dd, dict) and str(dd.get("value") or "").strip()
        ]
        merged_dyns_sk: list[dict[str, Any]] = []
        suppressed_single_idx: set[int] = set()
        for i_d, d_comp in enumerate(raw_dyns_sk):
            v_c = str(d_comp.get("value") or "").strip().lower()
            if len(v_c) < 2 or float(d_comp.get("conf") or 0.0) < 0.38:
                continue
            cx_c = float(d_comp.get("cx_clean") or 0.0)
            cy_c = float(d_comp.get("cy_clean") or 0.0)
            best_conf = float(d_comp.get("conf") or 0.0)
            for j_d, d_sub in enumerate(raw_dyns_sk):
                if j_d == i_d:
                    continue
                v_s = str(d_sub.get("value") or "").strip().lower()
                if len(v_s) == 1 and v_s in v_c:
                    if abs(float(d_sub.get("cx_clean") or 0.0) - cx_c) <= 2.6 * avg_sp_sk and abs(float(d_sub.get("cy_clean") or 0.0) - cy_c) <= 2.6 * avg_sp_sk:
                        suppressed_single_idx.add(j_d)
                        best_conf = max(best_conf, float(d_sub.get("conf") or 0.0))
            d_comp["conf"] = best_conf
        for i_d, d_it in enumerate(raw_dyns_sk):
            if i_d not in suppressed_single_idx:
                merged_dyns_sk.append(d_it)
        hi_dyns = [
            dd for dd in merged_dyns_sk
            if float(dd.get("conf") or 0.0) >= 0.65 and str(dd.get("value") or "").strip()
        ]
        if hi_dyns and voices_out:
            v0_evs = voices_out[0]["events"]
            v0_ancs = by_v.get(voices_out[0]["voice"]) or []
            onset_pairs = [
                (ei, float(v0_ancs[ei].get("cx_clean") or 0.0))
                for ei in range(min(len(v0_evs), len(v0_ancs)))
                if v0_evs[ei].get("kind") == "note" and not v0_evs[ei].get("chord") and not v0_evs[ei].get("grace")
            ]
            if onset_pairs:
                for dd in hi_dyns:
                    dx_c = float(dd.get("cx_clean") or 0.0)
                    best_ei = min(onset_pairs, key=lambda pr: abs(pr[1] - dx_c))[0]
                    st_d = int(v0_evs[best_ei].get("staff") or voices_out[0].get("default_staff") or 1)
                    d_obj = {"type": "dynamics", "value": str(dd["value"]).strip().lower(), "staff": st_d}
                    v0_evs[best_ei].setdefault("directions_before", []).append(d_obj)

        # Pre-populate high-confidence Copista articulations (conf >= 0.45) onto nearest matching notehead
        # so weak models verify/keep staccato/staccatissimo/accent/tenuto in place instead of missing tiny dots!
        _cop_artic_map = {
            "artic_stacc": "staccato",
            "artic_acc": "accent",
            "artic_ten": "tenuto",
            "artic_marc": "strong-accent",
            "artic_stacciss": "staccatissimo",
            "artic_acc-soft": "soft-accent",
        }
        hi_artics = [
            ab for ab in (dm_sk.get("det_artic_boxes") or [])
            if isinstance(ab, dict)
            and float(ab.get("conf") or 0.0) >= 0.45
            and str(ab.get("label") or "").strip().lower() in _cop_artic_map
        ]
        if hi_artics and voices_out:
            # Build staff y-mid lookup to assign each articulation to its home staff
            _st_ymids_sk: dict[int, float] = {}
            for _sm_a in (staves_matched or []):
                if isinstance(_sm_a, dict):
                    _st_ymids_sk[int(_sm_a.get("staff_local_idx") or 1)] = 0.5 * (
                        float(_sm_a.get("y0_clean") or 0.0) + float(_sm_a.get("y1_clean") or 0.0)
                    )
            all_note_cands_sk: list[tuple[int, float, float, dict[str, Any]]] = []
            for _vo in voices_out:
                _vo_evs = _vo.get("events") or []
                _vo_ancs = by_v.get(_vo["voice"]) or []
                _vo_def_st = int(_vo.get("default_staff") or 1)
                for _ei_a in range(min(len(_vo_evs), len(_vo_ancs))):
                    _ev_a = _vo_evs[_ei_a]
                    if _ev_a.get("kind") == "note" and not _ev_a.get("chord") and not _ev_a.get("grace"):
                        all_note_cands_sk.append((
                            int(_ev_a.get("staff") or _vo_def_st),
                            float(_vo_ancs[_ei_a].get("cx_clean") or 0.0),
                            float(_vo_ancs[_ei_a].get("cy_clean") or 0.0),
                            _ev_a,
                        ))
            if all_note_cands_sk:
                for ab in hi_artics:
                    _ax = float(ab.get("cx_clean") or 0.0)
                    _ay = float(ab.get("cy_clean") or 0.0)
                    _art_name = _cop_artic_map[str(ab["label"]).strip().lower()]
                    _pref_st = (
                        min(_st_ymids_sk.items(), key=lambda kv: abs(kv[1] - _ay))[0]
                        if _st_ymids_sk
                        else None
                    )
                    _pool_a = [c for c in all_note_cands_sk if _pref_st is None or c[0] == _pref_st] or all_note_cands_sk
                    _close_a = [c for c in _pool_a if abs(c[1] - _ax) <= 1.8 * avg_sp_sk]
                    if not _close_a:
                        continue
                    _best_a = min(_close_a, key=lambda c: abs(c[1] - _ax) + 0.15 * abs(c[2] - _ay))
                    _al_ev = _best_a[3].setdefault("articulations", [])
                    if _art_name not in [str(x).lower() for x in _al_ev]:
                        _al_ev.append(_art_name)

        # Pre-populate high-confidence non-overlapping intra-bar slurs (conf >= 0.78) into skeleton
        # so weak models keep exact 4-note short slurs & LH bottom slurs instead of merging into 8-note slurs!
        hi_curves = sorted(
            [
                cb for cb in (dm_sk.get("det_curve_boxes") or [])
                if isinstance(cb, dict)
                and float(cb.get("conf") or 0.0) >= 0.78
                and (float(cb.get("x1_clean") or 0.0) - float(cb.get("x0_clean") or 0.0)) >= 1.8 * avg_sp_sk
            ],
            key=lambda x: -float(x.get("conf") or 0.0),
        )
        if hi_curves and voices_out:
            _st_bands_sl: list[tuple[int, float, float]] = []
            for _sm_sl in (staves_matched or []):
                if isinstance(_sm_sl, dict):
                    _st_bands_sl.append((
                        int(_sm_sl.get("staff_local_idx") or 1),
                        float(_sm_sl.get("y0_clean") or 0.0),
                        float(_sm_sl.get("y1_clean") or 0.0),
                    ))
            # Index non-chord, non-grace noteheads per voice with their event index & cx_clean
            _v_note_heads: dict[int, tuple[int, list[tuple[int, float, dict[str, Any]]]]] = {}
            for _vo_sl in voices_out:
                _vid_sl = int(_vo_sl.get("voice") or 1)
                _dst_sl = int(_vo_sl.get("default_staff") or 1)
                _vo_evs = _vo_sl.get("events") or []
                _vo_ancs = by_v.get(_vid_sl) or []
                _nhs: list[tuple[int, float, dict[str, Any]]] = []
                for _ei_s in range(min(len(_vo_evs), len(_vo_ancs))):
                    _ev_s = _vo_evs[_ei_s]
                    if _ev_s.get("kind") == "note" and not _ev_s.get("chord") and not _ev_s.get("grace"):
                        _nhs.append((_ei_s, float(_vo_ancs[_ei_s].get("cx_clean") or 0.0), _ev_s))
                if len(_nhs) >= 2:
                    _v_note_heads[_vid_sl] = (_dst_sl, _nhs)

            _placed_slur_spans: dict[int, list[tuple[int, int]]] = {}
            _sk_slur_num = 1
            for cb in hi_curves:
                _x0_c = float(cb.get("x0_clean") or 0.0)
                _x1_c = float(cb.get("x1_clean") or 0.0)
                _y0_c = float(cb.get("y0_clean") or 0.0)
                _y1_c = float(cb.get("y1_clean") or 0.0)
                _ym_c = 0.5 * (_y0_c + _y1_c)
                _pref_st_sl: int | None = None
                if _st_bands_sl:
                    # Reject curves far outside staff bands (neighbor-system bleed)
                    _min_y_all = min(b[1] for b in _st_bands_sl)
                    _max_y_all = max(b[2] for b in _st_bands_sl)
                    if _ym_c < _min_y_all - 4.5 * avg_sp_sk or _ym_c > _max_y_all + 4.5 * avg_sp_sk:
                        continue
                    _pref_st_sl = min(_st_bands_sl, key=lambda b: abs(_ym_c - 0.5 * (b[1] + b[2])))[0]

                _st1_y0_sl = next((b[1] for b in _st_bands_sl if b[0] == 1), None)
                _has_v1_v2_st1 = (
                    _pref_st_sl == 1
                    and 1 in _v_note_heads
                    and 2 in _v_note_heads
                    and _v_note_heads[1][0] == 1
                    and _v_note_heads[2][0] == 1
                    and len(_v_note_heads[2][1]) >= 2 * len(_v_note_heads[1][1])
                )
                _best_match: tuple[float, int, int, int, dict[str, Any], dict[str, Any]] | None = None
                for _vid_sl, (_dst_sl, _nhs) in _v_note_heads.items():
                    if _pref_st_sl is not None and _dst_sl != _pref_st_sl:
                        continue
                    _si_p = min(range(len(_nhs)), key=lambda k: abs(_nhs[k][1] - _x0_c))
                    _ei_p = min(range(len(_nhs)), key=lambda k: abs(_nhs[k][1] - _x1_c))
                    if _ei_p <= _si_p:
                        continue
                    _err_s = abs(_nhs[_si_p][1] - _x0_c)
                    _err_e = abs(_nhs[_ei_p][1] - _x1_c)
                    if _err_s > 2.4 * avg_sp_sk or _err_e > 2.4 * avg_sp_sk:
                        continue
                    # Skip adjacent same-pitch pairs (those are ties, not slurs)
                    if _ei_p == _si_p + 1:
                        _p_s = str(_nhs[_si_p][2].get("pitch") or "").strip().upper()
                        _p_e = str(_nhs[_ei_p][2].get("pitch") or "").strip().upper()
                        if _p_s and _p_s == _p_e:
                            continue
                    # Skip if overlapping an already-placed skeleton slur on this voice
                    if any(not (_ei_p < ex_s or _si_p > ex_e) for ex_s, ex_e in _placed_slur_spans.get(_vid_sl, [])):
                        continue
                    _tot_err = _err_s + _err_e
                    # When staff=1 has both derived melody v1 (stem up) and fast accompaniment v2 (stem down),
                    # bias curves clearly above the staff toward v1 and inner curves toward v2.
                    if _has_v1_v2_st1 and _st1_y0_sl is not None:
                        _is_outer_hi = (_ym_c < _st1_y0_sl - 0.8 * avg_sp_sk) and ((_x1_c - _x0_c) >= 6.0 * avg_sp_sk)
                        if _is_outer_hi and _vid_sl == 2:
                            _tot_err += 2.0 * avg_sp_sk
                        elif not _is_outer_hi and _vid_sl == 1:
                            _tot_err += 2.0 * avg_sp_sk
                    if _best_match is None or _tot_err < _best_match[0]:
                        _best_match = (_tot_err, _vid_sl, _si_p, _ei_p, _nhs[_si_p][2], _nhs[_ei_p][2])

                if _best_match is not None:
                    _, _vid_hit, _si_hit, _ei_hit, _ev_s_hit, _ev_e_hit = _best_match
                    _sl_n = _sk_slur_num
                    _sk_slur_num = 1 if _sk_slur_num >= 6 else (_sk_slur_num + 1)
                    _ev_s_hit.setdefault("slurs", []).append({"type": "start", "number": _sl_n})
                    _ev_e_hit.setdefault("slurs", []).append({"type": "stop", "number": _sl_n})
                    _placed_slur_spans.setdefault(_vid_hit, []).append((_si_hit, _ei_hit))
        m_obj: dict[str, Any] = {
            "global_m": gm,
            "bar_in_system": bis_by_gm.get(gm, 1),
            "voices": voices_out,
        }
        if is_unm_bar:
            m_obj["unmeasured"] = True
        else:
            m_obj["time_sig"] = eff_ts_bar
        sk_measures.append(m_obj)

    return json.dumps({"measures": sk_measures}, ensure_ascii=False, separators=(",", ":"))


_TUPLET_TYPE_Q = {
    "breve": (8, 1),
    "whole": (4, 1),
    "half": (2, 1),
    "quarter": (1, 1),
    "eighth": (1, 2),
    "16th": (1, 4),
    "32nd": (1, 8),
    "64th": (1, 16),
    "128th": (1, 32),
}

_TUPLET_TYPE_ZH = {
    "whole": "全音符",
    "half": "二分",
    "quarter": "四分",
    "eighth": "八分",
    "16th": "十六分",
    "32nd": "三十二分",
    "64th": "六十四分",
}


def _parse_meter_fraction(ts_str: str) -> tuple[int, int, Any, bool] | None:
    """Parse time signature string into (beats_n, beat_t, bar_q_fraction, is_compound)."""
    from fractions import Fraction

    raw = str(ts_str or "").strip()
    if raw.upper() == "C":
        raw = "4/4"
    elif raw.upper() in ("C|", "CUT"):
        raw = "2/2"
    m_ts = re.fullmatch(r"\s*(\d+)\s*/\s*(\d+)\s*", raw)
    if not m_ts:
        return None
    beats_n, beat_t = int(m_ts.group(1)), int(m_ts.group(2))
    if beats_n <= 0 or beat_t <= 0:
        return None
    bar_q = Fraction(beats_n * 4, beat_t)
    is_compound = (beat_t in (8, 16) and beats_n in (6, 9, 12, 15)) or (
        beat_t == 4 and beats_n in (6, 9, 12)
    )
    return beats_n, beat_t, bar_q, is_compound


def _dx_uniformity_stats(cxs: list[float]) -> tuple[float, float, float] | None:
    """Return (cv, max_over_median, max_over_min) for consecutive horizontal spacings, or None if unreliable."""
    if len(cxs) < 3:
        return None
    dxs = [cxs[i + 1] - cxs[i] for i in range(len(cxs) - 1)]
    if any(dx <= 1.0 for dx in dxs):
        return None
    mean_dx = sum(dxs) / len(dxs)
    if mean_dx <= 1.0:
        return None
    var_dx = sum((x - mean_dx) ** 2 for x in dxs) / len(dxs)
    cv = (var_dx ** 0.5) / mean_dx
    sdxs = sorted(dxs)
    med_dx = sdxs[len(sdxs) // 2]
    min_dx = sdxs[0]
    max_dx = sdxs[-1]
    if med_dx <= 1.0 or min_dx <= 1.0:
        return None
    return cv, (max_dx / med_dx), (max_dx / min_dx)


def _collapse_anchors_to_attacks(
    ancs: list[dict[str, Any]],
    *,
    staff_filter: int | None = None,
    voice_filter: int | None = None,
) -> list[dict[str, Any]]:
    """Collapse Copista note/rest anchors into non-grace onset attacks (merging chord tones)."""
    from fractions import Fraction

    attacks: list[dict[str, Any]] = []
    for a in ancs:
        if not isinstance(a, dict):
            continue
        k = str(a.get("kind") or "note").strip().lower()
        if k not in ("note", "rest") or a.get("grace"):
            continue
        if staff_filter is not None and int(a.get("staff") or 1) != staff_filter:
            continue
        if voice_filter is not None and int(a.get("voice") or 1) != voice_filter:
            continue
        cx_raw = a.get("cx_clean")
        cx_val = float(cx_raw) if isinstance(cx_raw, (int, float)) else None
        is_chord_cont = bool(a.get("chord"))
        if (
            not is_chord_cont
            and k == "note"
            and attacks
            and attacks[-1]["kind"] == "note"
            and cx_val is not None
            and attacks[-1]["cx"] is not None
            and abs(cx_val - attacks[-1]["cx"]) <= 5.0
        ):
            is_chord_cont = True
        if is_chord_cont and attacks:
            if cx_val is not None:
                prev_cxs = attacks[-1]["_cxs"]
                prev_cxs.append(cx_val)
                attacks[-1]["cx"] = sum(prev_cxs) / len(prev_cxs)
            d_i = int(a.get("dots") or 0)
            if d_i > attacks[-1]["dots"]:
                attacks[-1]["dots"] = d_i
                bq_num, bq_den = _TUPLET_TYPE_Q.get(attacks[-1]["dur_type"], (0, 1))
                if bq_num > 0:
                    bq = Fraction(bq_num, bq_den)
                    if d_i == 1:
                        bq *= Fraction(3, 2)
                    elif d_i == 2:
                        bq *= Fraction(7, 4)
                    attacks[-1]["base_q"] = bq
                    attacks[-1]["eff_q"] = bq
            continue

        dur_t = str(a.get("type_draft") or "").strip().lower()
        tq = _TUPLET_TYPE_Q.get(dur_t)
        if tq is None:
            continue
        bq = Fraction(tq[0], tq[1])
        dots_n = int(a.get("dots") or 0)
        if dots_n == 1:
            bq *= Fraction(3, 2)
        elif dots_n == 2:
            bq *= Fraction(7, 4)
        tup_d = a.get("tuplet_draft")
        has_tup = isinstance(tup_d, dict) and bool(tup_d.get("actual")) and bool(tup_d.get("normal"))
        eff_q = bq * Fraction(int(tup_d["normal"]), int(tup_d["actual"])) if has_tup else bq
        attacks.append({
            "kind": k,
            "dur_type": dur_t,
            "dots": dots_n,
            "base_q": bq,
            "eff_q": eff_q,
            "has_tuplet": has_tup,
            "cx": cx_val,
            "_cxs": [cx_val] if cx_val is not None else [],
        })
    return attacks


def _collapse_events_to_attacks(
    events: list[dict[str, Any]],
    cop_attacks: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Collapse written voice events into non-grace onset attacks (optionally attaching aligned Copista cx)."""
    from fractions import Fraction

    attacks: list[dict[str, Any]] = []
    for ev in events:
        if not isinstance(ev, dict):
            continue
        k = str(ev.get("kind") or "note").strip().lower()
        if k not in ("note", "rest") or ev.get("grace") or ev.get("chord"):
            continue
        dur_t = str(ev.get("type") or "").strip().lower()
        tq = _TUPLET_TYPE_Q.get(dur_t)
        if tq is None:
            continue
        bq = Fraction(tq[0], tq[1])
        dots_n = int(ev.get("dots") or 0)
        if dots_n == 1:
            bq *= Fraction(3, 2)
        elif dots_n == 2:
            bq *= Fraction(7, 4)
        tup_d = ev.get("tuplet")
        has_tup = (
            isinstance(tup_d, dict)
            and int(tup_d.get("actual") or 0) > 0
            and int(tup_d.get("normal") or 0) > 0
        )
        eff_q = bq * Fraction(int(tup_d["normal"]), int(tup_d["actual"])) if has_tup else bq
        attacks.append({
            "kind": k,
            "dur_type": dur_t,
            "dots": dots_n,
            "base_q": bq,
            "eff_q": eff_q,
            "has_tuplet": has_tup,
            "cx": None,
        })
    if cop_attacks and len(cop_attacks) == len(attacks):
        for wa, ca in zip(attacks, cop_attacks):
            wa["cx"] = ca.get("cx")
    return attacks


def _solve_safe_implicit_tuplet_candidates(
    attacks: list[dict[str, Any]],
    ts_str: str,
    *,
    prev_tuplet: tuple[int, int] | None = None,
    has_det_tuplet: bool = False,
    det_tuplet_types: list[int] | None = None,
    allow_tremolo_promote: bool = False,
) -> list[dict[str, Any]]:
    """4-Gate Safe Implicit Tuplet Solver (hint-only, NEVER mutates JSON).

    Gate 1: Meter-aware legal ratio whitelist (simple vs compound meters — allows 2:3 duplets in 6/8, 9/8, 12/8).
    Gate 2: Exact Fraction closure + contiguous homogeneous run + beat-span sanity + horizontal spacing CV check.
    Gate 3: Cross-bar simile priority (prev_tuplet) + ambiguity silence (>2 competing implicit ratios -> []).
    Gate 4 (optional via allow_tremolo_promote): Detects single-stem tremolo slashes misread as 16th beams on
            globally uniform horizontal grids (e.g. Sibelius 5 Violas/Cellos M2: 12 evenly spaced dotted 16ths ->
            dotted 8th + tremolo:1 + 3:2 triplet).
    """
    from fractions import Fraction

    parsed_ts = _parse_meter_fraction(ts_str)
    if not parsed_ts or not attacks:
        return []
    beats_n, beat_t, bar_q, is_compound = parsed_ts

    # Gate 1: Meter-aware legal ratio whitelist (actual, normal) & beat-aligned legal spans
    if is_compound:
        whitelist = [(2, 3), (4, 3), (3, 2), (5, 3), (5, 6), (7, 6)]
        legal_spans = {
            Fraction(1, 4),
            Fraction(1, 2),
            Fraction(3, 4),
            Fraction(3, 2),
            Fraction(3, 1),
            Fraction(9, 2),
            Fraction(6, 1),
        }
    else:
        whitelist = [(3, 2), (5, 4), (6, 4), (7, 4), (9, 8), (10, 8), (11, 8), (12, 8)]
        legal_spans = {
            Fraction(1, 4),
            Fraction(1, 2),
            Fraction(3, 4),
            Fraction(1, 1),
            Fraction(3, 2),
            Fraction(2, 1),
            Fraction(3, 1),
            Fraction(4, 1),
            Fraction(6, 1),
        }

    det_set = {int(x) for x in (det_tuplet_types or []) if str(x).isdigit()}

    def _run_dx_ok(run_items: list[dict[str, Any]], group_a: int) -> bool:
        if group_a < 3:
            return True
        cxs = [it["cx"] for it in run_items if isinstance(it.get("cx"), (int, float))]
        if len(cxs) != len(run_items) or len(cxs) < group_a:
            return True
        stats = _dx_uniformity_stats(cxs)
        if stats is None:
            return True
        cv, max_med, _ = stats
        return cv <= 0.28 and max_med <= 1.65

    def _search_direct(
        atk_list: list[dict[str, Any]],
        *,
        tremolo_promoted: bool = False,
        promo_from: str = "",
    ) -> list[dict[str, Any]]:
        cur_q = sum((a["eff_q"] for a in atk_list), Fraction(0, 1))
        need_delta = bar_q - cur_q
        if need_delta == 0:
            return []

        # Group contiguous untupleted runs sharing the same (base_q, dur_type, dots)
        runs_by_key: dict[tuple[Fraction, str, int], list[list[dict[str, Any]]]] = {}
        cur_key: tuple[Fraction, str, int] | None = None
        cur_run: list[dict[str, Any]] = []
        for a in atk_list:
            if a.get("has_tuplet"):
                if cur_run and cur_key is not None:
                    runs_by_key.setdefault(cur_key, []).append(cur_run)
                cur_key = None
                cur_run = []
                continue
            k = (a["base_q"], a["dur_type"], int(a.get("dots") or 0))
            if k == cur_key:
                cur_run.append(a)
            else:
                if cur_run and cur_key is not None:
                    runs_by_key.setdefault(cur_key, []).append(cur_run)
                cur_key = k
                cur_run = [a]
        if cur_run and cur_key is not None:
            runs_by_key.setdefault(cur_key, []).append(cur_run)

        found: list[dict[str, Any]] = []
        for rank_idx, (act, norm) in enumerate(whitelist):
            for (d_q, d_type, d_dots), runs in runs_by_key.items():
                # Compound-meter 2:3 duplets belong on beat/eighth level (eighth/quarter/half), never 16th/32nd
                if (act, norm) == (2, 3) and d_type not in ("eighth", "quarter", "half"):
                    continue
                span_q = norm * d_q
                if span_q not in legal_spans or span_q > bar_q:
                    continue
                group_delta = Fraction(norm - act, 1) * d_q
                if group_delta == 0:
                    continue
                # Must have same sign as need_delta and divide need_delta EXACTLY
                if (need_delta > 0) != (group_delta > 0):
                    continue
                m_frac = need_delta / group_delta
                if m_frac.denominator != 1 or m_frac.numerator < 1:
                    continue
                m_groups = m_frac.numerator

                # Count how many disjoint contiguous groups of size `act` pass dx uniformity & note ratio
                usable_groups = 0
                for run in runs:
                    if len(run) < act:
                        continue
                    note_cnt = sum(1 for x in run if x.get("kind") == "note")
                    if note_cnt == 0 or note_cnt * 2 < len(run):
                        continue
                    if not _run_dx_ok(run, act):
                        continue
                    usable_groups += len(run) // act
                if usable_groups < m_groups:
                    continue

                is_simile = (prev_tuplet is not None and prev_tuplet == (act, norm))
                is_det_match = (act in det_set)
                prio = 0 if is_simile else (1 if is_det_match else (2 + rank_idx))
                found.append({
                    "actual": act,
                    "normal": norm,
                    "groups": m_groups,
                    "dur_type": d_type,
                    "dots": d_dots,
                    "span_q": float(span_q),
                    "bar_q": float(bar_q),
                    "raw_q": float(cur_q),
                    "is_simile": is_simile,
                    "is_det_match": is_det_match,
                    "tremolo_promoted": tremolo_promoted,
                    "promo_from": promo_from,
                    "priority": prio,
                })
        return found

    cands = _search_direct(attacks, tremolo_promoted=False)

    # Gate 4 (optional): Underfull bar where single-stem tremolo slashes were misread as an extra beam
    # Supports BOTH:
    #   - 16th -> eighth + tremolo:1 (e.g. Sibelius P8 Violas/Cellos M2: 12x dotted-8th + tremolo:1 + 3:2)
    #   - 32nd -> 16th + tremolo:1 (e.g. Sibelius P11 strings: 24x 16th + tremolo:1 misread as 32nd or 16th+32nd)
    if allow_tremolo_promote and len(cands) <= 1:
        cur_q = sum((a["eff_q"] for a in attacks), Fraction(0, 1))
        note_atks = [a for a in attacks if a.get("kind") == "note" and not a.get("has_tuplet")]
        if cur_q < bar_q and len(attacks) >= 6:
            cxs_all = [a["cx"] for a in attacks if isinstance(a.get("cx"), (int, float))]
            grid_strict_ok = True
            grid_loose_ok = True
            if len(cxs_all) == len(attacks):
                st_all = _dx_uniformity_stats(cxs_all)
                grid_strict_ok = st_all is not None and st_all[0] <= 0.22 and st_all[1] <= 1.55
                grid_loose_ok = st_all is not None and st_all[0] <= 0.28 and st_all[1] <= 1.75

            # Tier B1: All-note bar of 32nd/16th where 3rd tremolo dash was misread as 32nd beam
            if not cands and len(note_atks) == len(attacks):
                n_32 = sum(1 for a in attacks if a["dur_type"] == "32nd")
                n_16_or_32 = sum(1 for a in attacks if a["dur_type"] in ("32nd", "16th"))
                if grid_loose_ok and n_16_or_32 == len(attacks) and (n_32 >= 3 or n_32 * 4 >= len(attacks)):
                    dot_counts: dict[int, int] = {}
                    for a in attacks:
                        di = int(a.get("dots") or 0)
                        dot_counts[di] = dot_counts.get(di, 0) + 1
                    maj_dot, maj_cnt = max(dot_counts.items(), key=lambda kv: kv[1])
                    if maj_cnt * 4 >= len(attacks) * 3:
                        promo_bq = Fraction(1, 4) * (Fraction(3, 2) if maj_dot == 1 else (Fraction(7, 4) if maj_dot == 2 else Fraction(1, 1)))
                        promoted_32 = [
                            {**a, "dur_type": "16th", "dots": maj_dot, "base_q": promo_bq, "eff_q": promo_bq}
                            for a in attacks
                        ]
                        promo_q = sum((a["eff_q"] for a in promoted_32), Fraction(0, 1))
                        if promo_q == bar_q:
                            cands.append({
                                "actual": 1,
                                "normal": 1,
                                "groups": len(promoted_32),
                                "dur_type": "16th",
                                "dots": maj_dot,
                                "span_q": float(bar_q),
                                "bar_q": float(bar_q),
                                "raw_q": float(cur_q),
                                "is_simile": False,
                                "is_det_match": False,
                                "tremolo_promoted": True,
                                "promo_from": "32nd",
                                "priority": 2,
                            })
                        else:
                            cands.extend(_search_direct(promoted_32, tremolo_promoted=True, promo_from="32nd"))

            # Tier B2: Mixed-rhythm bar with >=6 32nd notes where promoting those 32nds -> 16th closes bar_q EXACTLY
            if not any(c.get("tremolo_promoted") for c in cands):
                idx_32 = [i for i, a in enumerate(attacks) if a.get("kind") == "note" and not a.get("has_tuplet") and a["dur_type"] == "32nd"]
                if len(idx_32) >= 6:
                    promoted_mix = [
                        (
                            {**a, "dur_type": "16th", "base_q": a["base_q"] * 2, "eff_q": a["eff_q"] * 2}
                            if i in idx_32 else a
                        )
                        for i, a in enumerate(attacks)
                    ]
                    if sum((a["eff_q"] for a in promoted_mix), Fraction(0, 1)) == bar_q:
                        cands.append({
                            "actual": 1,
                            "normal": 1,
                            "groups": len(idx_32),
                            "dur_type": "16th",
                            "dots": 0,
                            "span_q": float(bar_q),
                            "bar_q": float(bar_q),
                            "raw_q": float(cur_q),
                            "is_simile": False,
                            "is_det_match": False,
                            "tremolo_promoted": True,
                            "promo_from": "32nd",
                            "priority": 2,
                        })

            # Tier A: All-note bar of 16th/eighth where 2nd tremolo dash was misread as 16th beam
            if not cands and len(note_atks) == len(attacks):
                n_16 = sum(1 for a in attacks if a["dur_type"] == "16th")
                n_8_or_16 = sum(1 for a in attacks if a["dur_type"] in ("16th", "eighth"))
                if grid_strict_ok and n_8_or_16 == len(attacks) and n_16 * 2 >= len(attacks):
                    dot_counts = {}
                    for a in attacks:
                        di = int(a.get("dots") or 0)
                        dot_counts[di] = dot_counts.get(di, 0) + 1
                    maj_dot, maj_cnt = max(dot_counts.items(), key=lambda kv: kv[1])
                    if maj_cnt * 4 >= len(attacks) * 3:
                        promo_bq = Fraction(1, 2) * (Fraction(3, 2) if maj_dot == 1 else (Fraction(7, 4) if maj_dot == 2 else Fraction(1, 1)))
                        promoted_atks = [
                            {**a, "dur_type": "eighth", "dots": maj_dot, "base_q": promo_bq, "eff_q": promo_bq}
                            for a in attacks
                        ]
                        promo_q = sum((a["eff_q"] for a in promoted_atks), Fraction(0, 1))
                        if promo_q == bar_q:
                            cands.append({
                                "actual": 1,
                                "normal": 1,
                                "groups": len(promoted_atks),
                                "dur_type": "eighth",
                                "dots": maj_dot,
                                "span_q": float(bar_q),
                                "bar_q": float(bar_q),
                                "raw_q": float(cur_q),
                                "is_simile": False,
                                "is_det_match": False,
                                "tremolo_promoted": True,
                                "promo_from": "16th",
                                "priority": 3,
                            })
                        else:
                            cands.extend(_search_direct(promoted_atks, tremolo_promoted=True, promo_from="16th"))

    if not cands:
        return []

    # Deduplicate by (actual, normal, dur_type, dots, tremolo_promoted)
    dedup: dict[tuple[Any, ...], dict[str, Any]] = {}
    for c in sorted(cands, key=lambda x: (x["priority"], x["groups"], -x["span_q"])):
        k = (c["actual"], c["normal"], c["dur_type"], c["dots"], c["tremolo_promoted"])
        if k not in dedup:
            dedup[k] = c
    ranked = list(dedup.values())

    # Gate 3: Cross-bar simile priority + Ambiguity Silence (counted by distinct REDUCED fractions,
    # so equivalent groupings like 3:2 / 6:4 / 12:8 are recognized as the SAME proportional ratio)
    simile_hits = [c for c in ranked if c["is_simile"]]
    if simile_hits:
        return simile_hits[:2]
    if has_det_tuplet or det_set:
        return ranked[:2]

    distinct_reduced = list(dict.fromkeys(Fraction(c["actual"], c["normal"]) for c in ranked))
    if len(distinct_reduced) > 2:
        return []
    if len(distinct_reduced) == 2:
        canonical_core = {
            Fraction(3, 2),
            Fraction(2, 3),
            Fraction(4, 3),
            Fraction(5, 4),
            Fraction(7, 4),
        }
        if not any(r in canonical_core for r in distinct_reduced):
            return []
    # Prefer the simplest canonical grouping per reduced ratio (e.g. 3:2 over 12:8), keeping 6:4 only if no second distinct ratio exists
    compact: list[dict[str, Any]] = []
    seen_red: set[Fraction] = set()
    for c in ranked:
        rf = Fraction(c["actual"], c["normal"])
        if rf not in seen_red:
            seen_red.add(rf)
            compact.append(c)
    if len(compact) == 1:
        for c in ranked:
            if c is not compact[0] and c["actual"] <= 6:
                compact.append(c)
                break
    return compact[:2]


def _format_tuplet_candidate_zh(c: dict[str, Any], ts_str: str) -> str:
    """Format one safe implicit tuplet candidate into a crisp 1-line Chinese hint."""
    act = int(c["actual"])
    norm = int(c["normal"])
    grps = int(c["groups"])
    d_zh = _TUPLET_TYPE_ZH.get(str(c["dur_type"]), str(c["dur_type"]))
    if int(c.get("dots") or 0) == 1:
        d_zh = "附点" + d_zh
    elif int(c.get("dots") or 0) == 2:
        d_zh = "复附点" + d_zh
    bar_f = round(float(c["bar_q"]), 3)
    sim_tag = "（承接前一小节 simile 连音）" if c.get("is_simile") else ""
    if c.get("tremolo_promoted"):
        beam_lbl = "非32分第三条符杠" if str(c.get("promo_from") or "") == "32nd" else "非16分第二条符杠"
        if act == 1 and norm == 1:
            return (
                f"若符干短横为单音震音 tremolo:1（{beam_lbl}），还原为 {grps} 个{d_zh}+tremolo:1 恰好凑满 {ts_str}({bar_f:g}拍)"
            )
        return (
            f"若符干短横为单音震音 tremolo:1（{beam_lbl}），还原为 {grps} 组 {act}:{norm} {d_zh}连音{sim_tag}恰好凑满 {ts_str}({bar_f:g}拍)"
        )
    ratio_name = "二连音" if (act, norm) == (2, 3) else ("三连音" if act == 3 else f"{act}连音")
    return f"若把 {grps} 组 {act} 个{d_zh}标为 {act}:{norm} {ratio_name}{sim_tag}，拍数恰好闭合为 {ts_str}({bar_f:g}拍)"


def _detect_implicit_tuplet_fudge(
    mc: dict[str, Any],
    ts_str: str,
    cop_ancs: list[dict[str, Any]],
    *,
    prev_tuplet: tuple[int, int] | None = None,
    has_det_tuplet: bool = False,
    det_tuplet_types: list[int] | None = None,
) -> str | None:
    """Gate 4 (WorkBuddy soft guard): Detect weak-model rhythm distortion used to force beat_err==0
    on unprinted triplets or tremolo-triplet bars.
    Strictly scoped to single-voice bars with uniform Copista cx_clean spacing -> 0 false positives on
    genuine uneven rhythms (where dx1 ≈ 2*dx2) or genuine 2-voice polyphony.
    """
    active_voices = [
        v for v in (mc.get("voices") or [])
        if isinstance(v, dict)
        and any(
            isinstance(e, dict) and str(e.get("kind") or "note").strip().lower() == "note"
            for e in (v.get("events") or [])
        )
    ]
    if len(active_voices) != 1:
        return None
    evs = [e for e in (active_voices[0].get("events") or []) if isinstance(e, dict)]
    if any(isinstance(e.get("tuplet"), dict) and e["tuplet"].get("actual") for e in evs):
        return None

    cop_attacks = _collapse_anchors_to_attacks(cop_ancs)
    if len(cop_attacks) < 3:
        return None
    wr_attacks = _collapse_events_to_attacks(evs, cop_attacks)
    if not wr_attacks:
        return None

    # Pattern B1: Equal attack count, repeated uneven 3-note fudge (8+16+16 / 16+16+8 / q+8+8) on evenly spaced cx!
    _UNEVEN_TRIPLES = {
        (("eighth", 0), ("16th", 0), ("16th", 0)): "八分",
        (("16th", 0), ("16th", 0), ("eighth", 0)): "八分",
        (("quarter", 0), ("eighth", 0), ("eighth", 0)): "四分",
        (("eighth", 0), ("eighth", 0), ("quarter", 0)): "四分",
        (("eighth", 1), ("16th", 0), ("16th", 0)): "附点八分",
        (("16th", 0), ("16th", 0), ("eighth", 1)): "附点八分",
    }
    if len(wr_attacks) == len(cop_attacks):
        even_hits = 0
        hit_label = ""
        idx = 0
        while idx + 2 < len(wr_attacks):
            sig = tuple((wr_attacks[idx + k]["dur_type"], wr_attacks[idx + k]["dots"]) for k in range(3))
            lbl = _UNEVEN_TRIPLES.get(sig)
            if lbl:
                cxs3 = [cop_attacks[idx + k].get("cx") for k in range(3)]
                if all(isinstance(x, (int, float)) for x in cxs3):
                    dx1 = float(cxs3[1]) - float(cxs3[0])
                    dx2 = float(cxs3[2]) - float(cxs3[1])
                    if dx1 > 1.0 and dx2 > 1.0 and (max(dx1, dx2) / min(dx1, dx2)) <= 1.28:
                        even_hits += 1
                        hit_label = lbl
                        idx += 3
                        continue
            idx += 1
        min_req = 1 if (prev_tuplet == (3, 2) or has_det_tuplet) else 2
        if even_hits >= min_req:
            return (
                f"检出 {even_hits} 组被写成不均分节奏（如 8+16+16）的三音组合，但原图横向间距高度等距（比例≤1.28）；"
                f"请核对原图是否为作曲家省略数字的 3:2 {hit_label}三连音（若图上确实是附点/前八后十六则维持你的视觉判断）。"
            )

    # Pattern B2: Fabricated extra attacks (>= +3 over Copista) with repeating unequal filler while Copista grid is globally uniform
    if len(wr_attacks) >= len(cop_attacks) + 3 and len(cop_attacks) >= 6:
        cxs_all = [a.get("cx") for a in cop_attacks]
        if all(isinstance(x, (int, float)) for x in cxs_all):
            st_all = _dx_uniformity_stats([float(x) for x in cxs_all])
            if st_all is not None and st_all[0] <= 0.22 and st_all[1] <= 1.55:
                # Check written events contain >=2 repeating unequal filler blocks (length 3 or 4)
                filler_hits = 0
                for blk_len in (4, 3):
                    if len(wr_attacks) % blk_len == 0 and len(wr_attacks) // blk_len >= 2:
                        blks = [
                            tuple((wr_attacks[i + k]["dur_type"], wr_attacks[i + k]["dots"]) for k in range(blk_len))
                            for i in range(0, len(wr_attacks), blk_len)
                        ]
                        if len(set(blks)) == 1 and len(set(blks[0])) >= 2:
                            filler_hits = len(blks)
                            break
                if filler_hits >= 2:
                    cands = _solve_safe_implicit_tuplet_candidates(
                        cop_attacks,
                        ts_str,
                        prev_tuplet=prev_tuplet,
                        has_det_tuplet=has_det_tuplet,
                        det_tuplet_types=det_tuplet_types,
                        allow_tremolo_promote=True,
                    )
                    if cands:
                        clue = _format_tuplet_candidate_zh(cands[0], ts_str)
                        return (
                            f"底稿仅检出 {len(cop_attacks)} 组横向均匀分布的音符/和弦（间距变异系数 cv={st_all[0]:.2f}），"
                            f"但你写了 {len(wr_attacks)} 组（多出 {len(wr_attacks) - len(cop_attacks)} 组且呈重复填充节奏）。"
                            f"请核对原图：{clue}；不要为了凑拍而凭空多写音符或把震音短横当成16分音符。"
                        )
    return None


def _extract_last_tuplet_from_measure(m_obj: dict[str, Any]) -> tuple[int, int] | None:
    """Extract the most frequent/last explicit tuplet (actual, normal) written in a measure for cross-bar simile."""
    last_t: tuple[int, int] | None = None
    for v in (m_obj.get("voices") or []):
        if not isinstance(v, dict):
            continue
        for ev in (v.get("events") or []):
            if not isinstance(ev, dict):
                continue
            td = ev.get("tuplet")
            if isinstance(td, dict):
                a = int(td.get("actual") or 0)
                n = int(td.get("normal") or 0)
                if a >= 2 and n >= 1 and a != n:
                    last_t = (a, n)
    return last_t


def _extract_beamed_tremolo_from_measure(m_obj: dict[str, Any]) -> int:
    """Return tremolo slash count (>=1) if measure has >=4 beamed notes (eighth/16th/32nd) with tremolo, else 0."""
    counts: dict[int, int] = {}
    for v in (m_obj.get("voices") or []):
        if not isinstance(v, dict):
            continue
        for ev in (v.get("events") or []):
            if not isinstance(ev, dict) or ev.get("grace") or ev.get("chord"):
                continue
            if str(ev.get("kind") or "note").strip().lower() != "note":
                continue
            dt = str(ev.get("type") or "").strip().lower()
            if dt not in ("eighth", "16th", "32nd"):
                continue
            tr_val = ev.get("tremolo")
            if isinstance(tr_val, int) and tr_val >= 1:
                counts[tr_val] = counts.get(tr_val, 0) + 1
            elif isinstance(tr_val, str) and tr_val.strip().isdigit() and int(tr_val.strip()) >= 1:
                iv = int(tr_val.strip())
                counts[iv] = counts.get(iv, 0) + 1
    if not counts:
        return 0
    best_t, best_cnt = max(counts.items(), key=lambda kv: kv[1])
    return best_t if best_cnt >= 4 else 0


def _single_voice_tuplet_math_hint(
    gm: int,
    ts_str: str,
    ancs: list[dict[str, Any]],
    d: dict[str, Any],
    *,
    n_staves: int,
    is_unpitched: bool,
    is_tab_pair: bool,
) -> str | None:
    """Compute exact 4-gate pure-math tuplet/tremolo hint for single-voice AND multi-staff per-voice bars
    so weak models stop distorting printed note types, fabricating attacks, or faking grace:true notes."""
    from fractions import Fraction

    if is_unpitched or is_tab_pair:
        return None
    has_tup_det = int(d.get("det_tuplet_count") or 0) >= 1 or bool(d.get("det_tuplet_types"))
    det_tt = [int(x) for x in (d.get("det_tuplet_types") or []) if str(x).isdigit()]
    parsed_ts = _parse_meter_fraction(ts_str)
    if not parsed_ts:
        return None
    beats_n, beat_t, bar_q, is_compound = parsed_ts

    if n_staves == 1 and int(d.get("voice_count") or 1) <= 1:
        atks = _collapse_anchors_to_attacks(ancs)
        if not atks:
            return None
        raw_q = sum((a["eff_q"] for a in atks), Fraction(0, 1))
        diff_q = raw_q - bar_q
        if abs(diff_q) <= Fraction(1, 16):
            return None
        cands = _solve_safe_implicit_tuplet_candidates(
            atks,
            ts_str,
            prev_tuplet=None,
            has_det_tuplet=has_tup_det,
            det_tuplet_types=det_tt,
            allow_tremolo_promote=True,
        )
        raw_f = round(float(raw_q), 3)
        bar_f = round(float(bar_q), 3)
        diff_f = round(float(diff_q), 3)
        if cands:
            clues = "；或".join(_format_tuplet_candidate_zh(c, ts_str) for c in cands[:2])
            sign_desc = f"超出 +{diff_f:g}拍" if diff_q > 0 else f"欠拍 {diff_f:g}拍"
            return (
                f"M{gm}: 单声部底稿正拍时值之和={raw_f:g}拍（相对 {beats_n}/{beat_t}={bar_f:g}拍 {sign_desc}），"
                f"数学闭合候选：{clues}（请核对原图，勿改坏印刷符尾、勿凭空增删音符或把正拍标成 grace:true）。"
            )
        if diff_q > Fraction(1, 16) and (has_tup_det or diff_q >= Fraction(1, 2)):
            return (
                f"M{gm}: 单声部底稿正拍时值之和={raw_f:g}拍，超出 {beats_n}/{beat_t}({bar_f:g}拍) +{diff_f:g}拍"
                + ("且检出连音符号" if has_tup_det else "")
                + "（请对照原图检查连音 tuplet 或拆双声部，勿改写印刷符尾或把正拍伪装成 grace:true）。"
            )
        return None

    by_sv: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for a in ancs:
        by_sv.setdefault((int(a.get("staff") or 1), int(a.get("voice") or 1)), []).append(a)
    hits: list[str] = []
    bar_f = round(float(bar_q), 3)
    for (st_i, vc_i), items in sorted(by_sv.items()):
        # Detect isolated bogus whole note inside a dense beamed voice (e.g. printed tuplet digit '3'/'6'
        # misread as a hollow whole notehead, inflating raw beat sum by +4.0q and masking the real tuplet!)
        whole_items = [
            a for a in items
            if a.get("kind") == "note" and not a.get("chord") and not a.get("grace")
            and str(a.get("type_draft") or "").lower() == "whole"
        ]
        beamed_items = [
            a for a in items
            if a.get("kind") == "note" and not a.get("chord") and not a.get("grace")
            and str(a.get("type_draft") or "").lower() in ("eighth", "16th", "32nd", "64th")
        ]
        stray_whole_note = len(whole_items) == 1 and len(beamed_items) >= 8
        eval_items = [a for a in items if a is not whole_items[0]] if stray_whole_note else items
        atks_sv = _collapse_anchors_to_attacks(eval_items)
        rq = sum((a["eff_q"] for a in atks_sv), Fraction(0, 1))
        exc = rq - bar_q
        if stray_whole_note:
            _wp = str(whole_items[0].get("pitch_draft") or "?")
            _extra_w = ""
            if len(atks_sv) >= 4 and Fraction(1, 8) <= exc <= Fraction(3, 1):
                cands_w = _solve_safe_implicit_tuplet_candidates(
                    atks_sv, ts_str, has_det_tuplet=True, det_tuplet_types=det_tt
                )
                _cand_s = (" → " + _format_tuplet_candidate_zh(cands_w[0], ts_str)) if cands_w else ""
                _extra_w = f"，去掉该假全音符后其余正拍合计={round(float(rq), 3):g}拍(超 {beats_n}/{beat_t}={bar_f:g}拍 +{round(float(exc), 3):g}拍{_cand_s})"
            hits.append(
                f"S{st_i} v{vc_i} 密集符杠中混入孤立全音符 {_wp}(极可能是将连音数字 3/6 误检为空心符头，请看微距图核实删除{_extra_w})"
            )
            continue
        if len(atks_sv) >= 4 and Fraction(1, 8) <= exc <= Fraction(3, 1):
            cands_sv = _solve_safe_implicit_tuplet_candidates(
                atks_sv, ts_str, has_det_tuplet=has_tup_det, det_tuplet_types=det_tt
            )
            if has_tup_det or cands_sv:
                extra_sv = (" → " + _format_tuplet_candidate_zh(cands_sv[0], ts_str)) if cands_sv else ""
                hits.append(f"S{st_i} v{vc_i} 正拍合计={round(float(rq), 3):g}拍(超 {beats_n}/{beat_t}={bar_f:g}拍 +{round(float(exc), 3):g}拍{extra_sv})")
    if not hits:
        return None
    return (
        f"M{gm}: 分声部连音拍数核对({'; '.join(hits)})"
        "（请对照微距图补写 tuplet，勿删音、勿造假 chord:true 或把正拍改成 grace:true）。"
    )


def _format_tab_pair_s1_draft_lines(
    gms: list[int],
    m_anchors: dict[int, list[dict[str, Any]]],
    *,
    tab_lines: int = 6,
    part_name: str = "",
) -> list[str]:
    """Build Copista S1 5-line pitch/duration draft lines WITH explicit S2 sounding pitch and
    fret-first lookup table (`5品→1弦|10品→2弦`) so weak models read the printed fret digit first
    instead of lazily copying string-1 candidates or shifting Guitar TAB up +1 octave."""
    from app.step4_omr.schema import default_tab_tuning, pitch_to_midi, tab_string_fret_to_midi

    pname_l = str(part_name or "").lower()
    tl = int(tab_lines or (4 if "bass" in pname_l else 6))
    tuning = default_tab_tuning(tl, part_name)
    open_midis = [(s, tab_string_fret_to_midi(s, 0, tuning)) for s in range(1, tl + 1)]
    is_oct_down = (
        any(k in pname_l for k in ("guitar", "bass", "吉他", "贝斯", "贝司"))
        and not any(k in pname_l for k in ("ukulele", "banjo", "mandolin", "尤克里里", "班卓", "曼陀林"))
    )

    def _sounding_name(p_str: str) -> str:
        if not is_oct_down:
            return p_str
        m = re.fullmatch(r"([A-G][#b]*)(-?\d+)", p_str.strip())
        if not m:
            return p_str
        return f"{m.group(1)}{int(m.group(2)) - 1}"

    def _cands(p_str: str) -> str:
        w_midi = pitch_to_midi(p_str)
        if w_midi is None:
            return ""
        s_midi = (w_midi - 12) if is_oct_down else w_midi
        hits = []
        for s_num, om in open_midis:
            if om is None:
                continue
            fr = s_midi - om
            if 0 <= fr <= 22:
                hits.append(f"{fr}品→{s_num}弦")
        s2_p = _sounding_name(p_str)
        if hits:
            return f"(S2={s2_p}: {'|'.join(hits[:4])})"
        return f"(S2={s2_p})"

    out: list[str] = []
    for gm in gms:
        ancs = [a for a in (m_anchors.get(gm) or []) if int(a.get("staff") or 1) == 1]
        if not ancs:
            out.append(f"  M{gm}: (S1未检出音符，请直接看图确认休止或扫弦/闷音)")
            continue
        toks: list[str] = []
        for a in ancs:
            k = a.get("kind") or "note"
            d_code = DUR_ABBREV.get(str(a.get("type_draft") or ""), str(a.get("type_draft") or "?"))
            dots = "." * int(a.get("dots") or 0)
            if k == "rest":
                toks.append(f"R/{d_code}{dots}")
                continue
            aid = a.get("anchor_id")
            p_str = str(a.get("pitch_draft") or "?")
            ch = "+" if a.get("chord") else ""
            gr = "gr:" if a.get("grace") else ""
            toks.append(f"#{aid}:{ch}{gr}{p_str}/{d_code}{dots}{_cands(p_str)}")
        out.append(f"  M{gm} (S1底稿 {len(ancs)}项): " + " ".join(toks))
    return out


def _build_workbuddy_window_prompt(
    job: Any,
    wm: dict[str, Any],
    entry_state: dict[str, Any],
    m_anchors: dict[int, list[dict[str, Any]]],
    density_by_gm: dict[int, dict[str, Any]] | None = None,
    *,
    staves_matched: list[dict[str, Any]] | None = None,
    meter_map: dict[int, str] | None = None,
    focus_staff: int | None = None,
    cross_staff_beat_guide: list[dict[str, Any]] | None = None,
    overbeat_macro_dir: Path | None = None,
) -> str:
    """Build a crisp Chinese single-image (or fine-grained focus-staff) Skeleton-First Patch prompt for WorkBuddy + DeepSeek."""
    if focus_staff is None and wm.get("focus_staff") is not None:
        focus_staff = int(wm["focus_staff"])
    if cross_staff_beat_guide is None and wm.get("cross_staff_beat_guide"):
        cross_staff_beat_guide = list(wm["cross_staff_beat_guide"])
    gms = [int(mw["global_m"]) for mw in (wm.get("measures_in_window") or []) if mw.get("global_m") is not None]
    if gms and staves_matched:
        entry_state = _entry_state_for_window(entry_state, gms[0], staves_matched)
    stype = str(job.staff_type or "5-line").strip().lower()
    is_tab_pair = bool(getattr(job, "is_tab_pair", False))
    is_drum = (stype == "drum-kit")
    is_vocal = bool(is_vocal_job(job))
    staves_st = entry_state.get("staves") or []
    clef_desc = ", ".join(
        f"S{s.get('staff', 1)}={s.get('clef', 'G2')}(调号{s.get('fifths', 0)})"
        for s in staves_st
        if isinstance(s, dict)
    )
    inst_lbl = f"{job.label_zh or job.canonical_instrument} ({job.canonical_instrument or ''})".strip()
    fg_mode = str(wm.get("fine_grained_mode") or "").strip().lower()
    m_span = f"M{gms[0]}" if len(gms) == 1 else f"M{gms[0]}-M{gms[-1]}"
    meta_line = (
        f"窗口 {m_span}" + (f" S{focus_staff}" if focus_staff is not None else "")
        + f" | 乐器: {inst_lbl} | 谱表: {clef_desc} | 入口拍号: {entry_state.get('time_sig') or '见图'} | 图宽 {wm.get('width_px', '?')}px (sp={wm.get('rendered_sp', '?')}px)"
    )
    if focus_staff is not None:
        task_line = (
            f"【任务】依次看 `view_image_path` 与下方续图（顶栏整小节对照，下方聚焦 S{focus_staff}、另一手虚化）。"
            f"以原图为最高真相，只输出 S{focus_staff}，把图上所有升降号/还原号(♮/×/bb)、符杠与连音、中途换谱号、连音线(同音ties/异音slurs)、演奏法(重音/跳音/保持音/琶音/延长号)、强弱记号、发夹线、8va/8vb、音乐术语与特殊符号完整搬进 JSON，拍数对齐锁定拍号，写单行 JSON 并运行 `save`。"
        )
    elif fg_mode == "paired_focus":
        task_line = (
            "【任务】依次看 `view_image_path`（前半小节）与下方续图（后半小节）：顶栏是整小节对照，中栏 S1 右手清晰（左手虚化），下栏 S2 左手清晰（右手虚化），青色虚线纵坐标对齐。"
            "以原图为最高真相，原地修改下方 JSON 骨架，把图上所有升降号/还原号(♮/×/bb)、符杠与连音、中途换谱号、连音线(同音ties/异音slurs)、演奏法(重音/跳音/保持音/琶音/延长号)、强弱记号、发夹线、8va/8vb、音乐术语与特殊符号完整搬进 JSON，拍数对齐锁定拍号，写单行 JSON 并运行 `save`。"
        )
    else:
        task_line = (
            "【任务】看 `view_image_path` 及附图，以原图为最高真相审校下方底稿，把图上所有升降号/还原号(♮/×/bb)、符杠与连音、中途换谱号、连音线(同音ties/异音slurs)、演奏法(重音/跳音/保持音/琶音/延长号)、强弱记号、发夹线、8va/8vb、音乐术语与特殊符号完整搬进 JSON，拍数对齐锁定拍号，写单行 JSON 并运行 `save`。"
        )
    lines = [meta_line, task_line]

    if is_tab_pair:
        tl = int(getattr(job, "tab_lines", 6) or 6)
        pname_l = str(job.canonical_instrument or job.label_zh or "").lower()
        is_oct_down = (
            any(k in pname_l for k in ("guitar", "bass", "吉他", "贝斯", "贝司"))
            and not any(k in pname_l for k in ("ukulele", "banjo", "mandolin", "尤克里里", "班卓", "曼陀林"))
        )
        oct_rule = (
            "吉他/贝斯五线谱 S1 是高八度记谱，S2(voice 5) 的 `pitch` 必须填比 S1 低 1 个八度的实音（即下方括号里给出的 `S2=...`，如 S1=G4 → S2=G3；严禁把 S1 八度直接抄进 S2 编出 12–20 品高八度假指法！）"
            if is_oct_down
            else "S2(voice 5) 的 `pitch` 填与 S1 对应的实音"
        )
        lines.append(
            f"【五线谱+{tl}线TAB 锁定铁律】1) **先锁 S1 音位，再读图上印刷品格数字反查弦号**：锁定 S1 五线谱 Copista 底稿音名与八度（图顶部红标），先看清 S2 TAB 上印出的真实数字（例如 `10`/`8`/`5`/`4`/`3`），再拿这个数字去查下方 `品→弦` 对照表得到唯一弦号（例如看到品格 10 查 `5品→1弦|10品→2弦` 得 `string:2, fret:10`；**严禁不看图上数字就默认照抄对照表第一项！**）；"
            f"2) {oct_rule}；`string` 编号 1=最细顶弦..{tl}=最粗底弦，`fret`=图上印出的整数品格；扫弦斜线设 `notehead='slash'` 且省去 string/fret；闷音 X 设 `notehead='x'`+`string` 省去 fret；"
            f"3) 逐拍补全同音延音线 `ties`（含跨小节与小节内，不要写进 slurs）、圆滑线 `slurs`、滑音(`slide`)/击勾弦(`hammer-on`/`pull-off`)/推弦(`bend`) 与和弦标记（和弦仅在图上实际印出时填写）。"
        )
        lines.append("【Copista-28m S1 底稿 + S2 实音与品格反查弦号表（先读图上品格数字，再查对应弦号，禁默认抄第一项！）】")
        lines.extend(_format_tab_pair_s1_draft_lines(gms, m_anchors, tab_lines=tl, part_name=job.canonical_instrument or job.label_zh or ""))
    elif is_drum:
        lines.append(
            "【5线架子鼓 is_unpitched=true（单小节高清直读）】省略 pitch/accidental；写 drum_piece + unpitched_display + notehead（镲片'x'、叮叮镲'diamond'、开踩镲'circle-x'）；voice 1=镲/军鼓/通鼓，voice 2=底鼓/踩镲。\n"
            "【标准5线鼓位速查（从上到下，按符头真实线间对照）】上加一间 G5=踩镲/吊镲(x/circle-x) | 第五线 F5=叮叮镲 Ride(x/diamond) | 第四间 E5=高音通鼓(tom_high) | 第四线 D5=中音通鼓(tom_mid) | 第三间 C5=军鼓(snare) | 第二间 A4=落地通鼓(tom_floor) | 第一间 F4=底鼓(kick) | 下加一间 D4=脚踏踩镲(hihat_pedal, x)。\n"
            "**严禁各小节套用同一套固定动次打次模板！**请按图逐拍实读每一颗镲片、军鼓、通鼓、底鼓与 16/32 分滚奏加花的真实线位、时值与连音(tuplet)。"
        )
    else:
        max_abs_fifths = max(
            [abs(int(s.get("fifths") or 0)) for s in staves_st if isinstance(s, dict)]
            + [abs(int(getattr(st, "key_fifths", 0) or 0)) for st in (getattr(job, "staves", None) or [])],
            default=0,
        )
        notes_extra: list[str] = []
        if max_abs_fifths >= 3:
            notes_extra.append("⚠️ 高调号（≥3升降号）：逐音看清印刷还原号(♮)、重升(×→double-sharp)、重降(bb→flat-flat)，勿盲抄底稿")
        if job.n_staves >= 2 and focus_staff is None:
            notes_extra.append("大谱表跨行符杠并入同一 voice 用 staff:1/2 区分，左右手各自满拍")
        if notes_extra:
            lines.append("【注意】" + "；".join(notes_extra) + "。")

    if not is_drum and not is_tab_pair and stype != "tab":
        # Normalize polyphonic single-staff anchors (stem voice unification, shared rests, over-budget 3-beam 32nds)
        clean_gray_wb: Any = None
        _cp_wb = Path(str(getattr(job, "clean_path", "") or ""))
        if _cp_wb.is_file():
            try:
                import numpy as _np_wb
                from PIL import Image as _Img_wb
                clean_gray_wb = _np_wb.asarray(_Img_wb.open(_cp_wb).convert("L"), dtype=_np_wb.uint8)
            except Exception:
                clean_gray_wb = None
        norm_m_anchors = dict(m_anchors)
        for _gm_n in gms:
            _ts_n = str((meter_map or {}).get(_gm_n) or entry_state.get("time_sig") or "").strip()
            _is_unm_n = (_ts_n.lower() == "unmeasured")
            _p_ts_n = _parse_meter_fraction(_ts_n) if (_ts_n and not _is_unm_n) else None
            _bar_q_n = float(_p_ts_n[2]) if _p_ts_n else None
            _norm_gm = _normalize_polyphonic_bar_anchors(
                _gm_n,
                list(m_anchors.get(_gm_n) or []),
                bar_q=_bar_q_n,
                is_unmeasured=_is_unm_n,
                clean_gray=clean_gray_wb,
                staves_matched=staves_matched,
            )
            if focus_staff is not None:
                _norm_gm = [a for a in _norm_gm if int(a.get("staff") or 1) == focus_staff]
            norm_m_anchors[_gm_n] = _norm_gm
        sk_json = _build_copista_editable_json_skeleton(
            gms,
            wm,
            norm_m_anchors,
            entry_state,
            density_by_gm,
            staves_matched=staves_matched,
            meter_map=meter_map,
        )
        if sk_json:
            lines.append("【可编辑 JSON 骨架（保留正确音位与已有 clef_before，按图原地修正升降号/时值/连音并补全全部记号）】")
            lines.append(sk_json)
            _sk_warns: list[str] = []
            _sk_exact: list[str] = []
            _exact_staves_sk: set[int] = set()
            _non_exact_staves_sk: set[int] = set()
            _overbeat_best: tuple[float, int, int, bool] | None = None  # (over_q, gm, staff, has_rests)
            try:
                _sk_obj = json.loads(sk_json)
                for _sm in (_sk_obj.get("measures") or []):
                    _gm_w = int(_sm.get("global_m") or 0)
                    _ts_w = str(_sm.get("time_sig") or (meter_map or {}).get(_gm_w) or entry_state.get("time_sig") or "").strip()
                    if not _ts_w or _ts_w.lower() == "unmeasured":
                        continue
                    _pt_w = _parse_meter_fraction(_ts_w)
                    if not _pt_w:
                        continue
                    _bq_w = float(_pt_w[2])
                    for _sv in (_sm.get("voices") or []):
                        _q_v = 0.0
                        _evs_sv = _sv.get("events") or []
                        for _se in _evs_sv:
                            if _se.get("chord") or _se.get("grace"):
                                continue
                            _dq_e = _DUR_Q_MAP.get(str(_se.get("type") or "quarter").lower(), 1.0)
                            _dt_e = int(_se.get("dots") or 0)
                            if _dt_e == 1:
                                _dq_e *= 1.5
                            elif _dt_e == 2:
                                _dq_e *= 1.75
                            _tp_e = _se.get("tuplet")
                            if isinstance(_tp_e, dict) and _tp_e.get("actual") and _tp_e.get("normal"):
                                _dq_e *= float(_tp_e["normal"]) / float(_tp_e["actual"])
                            _q_v += _dq_e
                        _diff_v = _q_v - _bq_w
                        _st_sv = int(_sv.get("default_staff") or 1)
                        if _diff_v > 0.20 and len(_evs_sv) >= 6:
                            _has_rest_sv = any(isinstance(_se, dict) and _se.get("kind") == "rest" for _se in _evs_sv)
                            if _overbeat_best is None or _diff_v > _overbeat_best[0]:
                                _overbeat_best = (_diff_v, _gm_w, _st_sv, _has_rest_sv)
                        if abs(_diff_v) > 0.50:
                            _tag_v = f"超+{_diff_v:.2f}q" if _diff_v > 0 else f"缺{abs(_diff_v):.2f}q"
                            _sk_warns.append(f"M{_gm_w} S{_st_sv}/v{_sv.get('voice', 1)}={_q_v:.2f}q(目标{_bq_w:.2f}q, {_tag_v})")
                            _non_exact_staves_sk.add(_st_sv)
                        elif abs(_diff_v) <= 0.05 and len(_evs_sv) >= 2:
                            _sk_exact.append(f"M{_gm_w} S{_st_sv}/v{_sv.get('voice', 1)}={_q_v:.2f}q")
                            _exact_staves_sk.add(_st_sv)
                        else:
                            _non_exact_staves_sk.add(_st_sv)
            except Exception:
                pass
            if (
                _overbeat_best is not None
                and overbeat_macro_dir is not None
                and staves_matched
                and not (job.is_unpitched or is_tab_pair or stype in ("drum-kit", "tab", "1-line"))
            ):
                try:
                    from app.step4_omr.vision_crops import render_overbeat_level_c_crop
                    _ov_q, _ov_gm, _ov_st, _ov_rest = _overbeat_best
                    _ov_rec = render_overbeat_level_c_crop(
                        job.clean_path,
                        job.measure_boxes,
                        float(job.clean_bbox_px[0]),
                        float(job.clean_bbox_px[1]),
                        int(job.global_m_start),
                        staves_matched,
                        list(m_anchors.get(_ov_gm) or []),
                        overbeat_macro_dir,
                        unit_key=str(job.unit_key),
                        gm=_ov_gm,
                        staff=_ov_st,
                        over_q=_ov_q,
                        has_rests=_ov_rest,
                    )
                    if _ov_rec and _ov_rec.get("path"):
                        _cur_mvs = list(wm.get("macro_views") or [])
                        if not any(str(m.get("path") or "") == str(_ov_rec["path"]) for m in _cur_mvs):
                            _cur_mvs.append(_ov_rec)
                            wm["macro_views"] = _cur_mvs
                except Exception:
                    pass
            _pure_exact_staves = _exact_staves_sk - _non_exact_staves_sk
            if cross_staff_beat_guide:
                _bg_parts: list[str] = []
                for _br in cross_staff_beat_guide:
                    if not isinstance(_br, dict):
                        continue
                    _br_st = int(_br["staff"]) if _br.get("staff") is not None else focus_staff
                    # Suppress beat-onset projection for staves already EXACT in the skeleton so slightly
                    # left-shifted chords never mislead the model into deleting notes from a 4.00q bar!
                    if _br_st is not None and _br_st in _pure_exact_staves:
                        continue
                    _st_g = f"S{_br['staff']} " if _br.get("staff") is not None else ""
                    _bi_g = _br.get("beat")
                    _on_g = _br.get("onsets")
                    _ht_g = str(_br.get("hint") or "").strip()
                    _bg_parts.append(f"{_st_g}第{_bi_g}拍 {_on_g}起音" + (f"({_ht_g})" if _ht_g else ""))
                if _bg_parts:
                    lines.append("【跨谱表逐拍对齐参考】" + "；".join(_bg_parts))
            if _sk_exact:
                lines.append("✅ 底稿已恰好满拍（核对升降号/还原号与图上记号即可，勿拆和弦或改时值）：" + "；".join(_sk_exact))
            if _sk_warns:
                lines.append("⚠️ 骨架超/欠拍（按图核查连音/符杠/声部）：" + "；".join(_sk_warns))
        else:
            lines.append("【Copista 音位底稿（保留正确音位，按图补齐升降号/时值/连音与全部记号）】")
            lines.extend(_format_copista_skeleton_lines(gms, norm_m_anchors, n_staves=(1 if focus_staff is not None else int(job.n_staves or 1)), mask_accid_gms=None))

    if density_by_gm:
        radar_parts: list[str] = []
        for gm in gms:
            d = density_by_gm.get(gm) or {}
            if not d:
                continue
            items: list[str] = []
            if not job.is_unpitched and not is_tab_pair and stype != "tab":
                if int(d.get("mid_bar_clef_count") or 0) >= 1:
                    items.append(f"中途换谱号~{int(d['mid_bar_clef_count'])}")
                if int(d.get("det_accid_count") or 0) >= 1:
                    items.append(f"临时记号~{int(d['det_accid_count'])}")
            if int(d.get("det_curve_count") or 0) >= 1:
                items.append(f"连线~{int(d['det_curve_count'])}")
            if int(d.get("det_artic_count") or 0) >= 1:
                items.append(f"演奏法~{int(d['det_artic_count'])}")
            if not job.is_unpitched and not is_tab_pair and stype != "tab" and int(d.get("det_fermata_count") or 0) >= 1:
                items.append(f"延长号~{int(d['det_fermata_count'])}")
            det_dyns_r = [
                str(dd.get("value") or "").strip()
                for dd in (d.get("det_dynamics") or [])
                if isinstance(dd, dict) and float(dd.get("conf") or 0.0) >= 0.60 and str(dd.get("value") or "").strip()
            ]
            if det_dyns_r:
                items.append(f"力度[{'/'.join(det_dyns_r[:4])}]")
            elif int(d.get("det_expr_count") or 0) >= 1:
                items.append(f"力度/术语~{int(d['det_expr_count'])}")
            if int(d.get("det_ftrem_count") or 0) >= 1:
                items.append(f"双音震音~{int(d['det_ftrem_count'])}(tremolo_type start/stop)")
            if int(d.get("det_btrem_count") or 0) >= 1:
                items.append(f"单音震音~{int(d['det_btrem_count'])}")
            if int(d.get("det_arpeg_count") or 0) >= 1:
                items.append(f"琶音~{int(d['det_arpeg_count'])}(arpeggiate:true)")
            if int(d.get("grace_count") or 0) >= 1:
                items.append(f"倚音~{int(d['grace_count'])}")
            if not job.is_unpitched and not is_tab_pair and stype != "tab":
                t_types = list(d.get("det_tuplet_types") or [])
                t_cnt = int(d.get("det_tuplet_count") or 0)
                if t_types:
                    items.append(f"连音[{'/'.join(str(x) for x in t_types)}]")
                elif t_cnt >= 1:
                    items.append(f"连音~{t_cnt}")
            if is_vocal and float(d.get("ink_ratio_corridor") or 0.0) >= 0.03:
                items.append("歌词")
            if items:
                radar_parts.append(f"M{gm}(" + ", ".join(items) + ")")
        if radar_parts:
            lines.append("【图面记号线索】" + "；".join(radar_parts))

    macro_views = list(wm.get("macro_views") or [])
    if macro_views:
        m_descs = [
            f"{mv.get('label') or ('M' + str(mv.get('global_m')) + ' C档超拍预检')} (sp={mv.get('rendered_sp')}px): {mv.get('path')}"
            if mv.get("mode") == "overbeat_level_c"
            else (
                f"Part {mv.get('plate_index', idx_mv + 2)}/{mv.get('total_plates', len(macro_views) + 1)} (sp={mv.get('rendered_sp')}px): {mv.get('path')}"
                if fg_mode in ("paired_focus", "staff_split", "united_hd")
                else f"M{mv.get('global_m')} S{'+'.join(str(x) for x in (mv.get('staves') or []))} (sp={mv.get('rendered_sp')}px): {mv.get('path')}"
            )
            for idx_mv, mv in enumerate(macro_views)
            if mv.get("path")
        ]
        if m_descs:
            hdr_mv = "【本窗续图（请依次打开看完）】\n" if fg_mode in ("paired_focus", "staff_split", "united_hd") else "【本窗高清微距附图】\n"
            lines.append(hdr_mv + "\n".join(f"- {d}" for d in m_descs))

    ctx: dict[str, Any] = {
        "instrument": job.canonical_instrument or job.label_zh,
        "label_zh": job.label_zh,
        "staff_type": stype,
        "n_staves": job.n_staves,
        "is_unpitched": job.is_unpitched,
        "is_tab_pair": is_tab_pair,
        "tab_lines": int(getattr(job, "tab_lines", 0) or 0),
        "page_no": job.page_no,
        "system_idx": job.system_idx,
        "measures_expected": gms,
        "entry_state": entry_state,
        "time_signatures_prior": [
            t for t in (job.time_signatures_prior or [])
            if int(t.get("bar_in_system") or 0) in {int(mw.get("bar_in_system") or 0) for mw in (wm.get("measures_in_window") or [])}
        ],
    }
    if bool(getattr(job, "contemporary_extension", False)):
        from app.step4_omr.vlm_reader import CONTEMPORARY_MUSICXML_PROMPT_ADDENDUM

        ctx["contemporary_extension"] = True
        lines.append(CONTEMPORARY_MUSICXML_PROMPT_ADDENDUM)
    lines.append("CONTEXT_JSON:\n" + json.dumps(ctx, ensure_ascii=False))
    return "\n".join(lines)


def _build_precision_window_prompt(
    job: Any,
    wm: dict[str, Any],
    entry_state: dict[str, Any],
    m_anchors: dict[int, list[dict[str, Any]]],
    density_by_gm: dict[int, dict[str, Any]] | None = None,
    *,
    staves_matched: list[dict[str, Any]] | None = None,
) -> str:
    """Build a compact, low-noise per-window prompt tailored for weak/lightweight vision models."""
    gms = [int(mw["global_m"]) for mw in (wm.get("measures_in_window") or []) if mw.get("global_m") is not None]
    if gms and staves_matched:
        entry_state = _entry_state_for_window(entry_state, gms[0], staves_matched)
    stype = str(job.staff_type or "5-line").strip().lower()
    is_tab_pair = bool(getattr(job, "is_tab_pair", False))
    is_drum = (stype == "drum-kit")
    is_vocal = bool(is_vocal_job(job))
    lines = [
        "PRECISION MODE (1-2 bar ultra-zoomed window):",
        "Image 1 (zoom_clean_path) = zoomed original engraving (PRIMARY ground truth); Image 2 (anchored_path) = 5/6-color staff-line guide.",
        f"Transcribe measures {gms} in exact order without omitting any of the 5 musical layers (8va/8vb, mid-bar clefs, naturals ♮ & accidentals, slurs/ties, dynamics/wedges, articulations, ornaments/grace notes, pedal, lyrics, harmonies). Write COMPACT SINGLE-LINE JSON, run `save`, and verify `mark_omission_alerts` + `echo_summary` against Image 1.",
    ]
    if is_tab_pair:
        tl = int(getattr(job, "tab_lines", 6) or 6)
        lines.append(
            f"Paired 5-line + TAB ({tl} strings): Staff 1 (voice 1) = written pitch; Staff 2 (voice 5) = string (1=top thinnest..{tl}=bottom thickest) + fret (int) + sounding pitch. "
            "For fretless rhythmic slash strums, set notehead='slash' and OMIT string/fret; for muted X notes, set notehead='x' + string and OMIT fret. `save` runs automatic TAB math verification."
        )
    elif is_drum:
        lines.append(
            "5-line Drum Kit (is_unpitched=true): OMIT pitch/accidental; write drum_piece + unpitched_display + notehead (cymbals='x', open hi-hat='circle-x'); voice 1 = cymbals/snare, voice 2 = kick/pedal hi-hat."
        )
    else:
        staves_st = entry_state.get("staves") or []
        max_abs_fifths = max(
            [abs(int(s.get("fifths") or 0)) for s in staves_st if isinstance(s, dict)]
            + [abs(int(getattr(st, "key_fifths", 0) or 0)) for st in (getattr(job, "staves", None) or [])],
            default=0,
        )
        high_key_tip = " [HIGH KEY-SIG ALERT] Active key has >=3 sharps/flats — inspect the left of EVERY notehead for printed natural signs (♮) instead of blindly inheriting the key signature!" if max_abs_fifths >= 3 else ""
        lines.append(
            "Standard/classical/vocal staff: written `pitch` MUST include active key-signature sharps/flats; set `accidental` ONLY when printed on the page; do not omit 8va/8vb (`8va`='down', `8vb`='up'), mid-bar clefs, slurs, dynamics, wedges, articulations, pedal, grace notes, lyrics, or harmonies." + high_key_tip
        )

    # Per-Bar Mark Radar from $0 Step 4a telemetry (filtered cleanly by track type)
    if density_by_gm:
        radar_parts: list[str] = []
        for gm in gms:
            d = density_by_gm.get(gm) or {}
            if not d:
                continue
            items: list[str] = []
            if not job.is_unpitched and not is_tab_pair and stype != "tab":
                if int(d.get("mid_bar_clef_count") or 0) >= 1:
                    items.append(f"mid_bar_clef~{int(d['mid_bar_clef_count'])}")
                if int(d.get("det_accid_count") or 0) >= 2:
                    items.append(f"accidentals~{int(d['det_accid_count'])}")
            if int(d.get("det_curve_count") or 0) >= 1:
                items.append(f"slurs_ties~{int(d['det_curve_count'])}")
            if int(d.get("det_artic_count") or 0) >= 1:
                items.append(f"articulations~{int(d['det_artic_count'])}")
            if int(d.get("det_expr_count") or 0) >= 1:
                items.append(f"dynamics_expr~{int(d['det_expr_count'])}")
            if int(d.get("det_ftrem_count") or 0) >= 1:
                items.append(f"two_note_tremolo(fTrem)~{int(d['det_ftrem_count'])}[use tremolo_type:'start'/'stop']")
            if int(d.get("det_btrem_count") or 0) >= 1:
                items.append(f"single_tremolo(bTrem)~{int(d['det_btrem_count'])}")
            if int(d.get("grace_count") or 0) >= 1:
                items.append(f"grace~{int(d['grace_count'])}")
            if int(d.get("det_tuplet_count") or 0) >= 1:
                items.append(f"tuplets~{int(d['det_tuplet_count'])}")
            if is_vocal and float(d.get("ink_ratio_corridor") or 0.0) >= 0.03:
                items.append("lyrics_ink_detected")
            if items:
                radar_parts.append(f"M{gm}(" + ", ".join(items) + ")")
        if radar_parts:
            lines.append("PER-BAR MARK RADAR (Step 4a pre-scan — verify each item on Image 1): " + "; ".join(radar_parts))

    ctx: dict[str, Any] = {
        "instrument": job.canonical_instrument or job.label_zh,
        "label_zh": job.label_zh,
        "staff_type": stype,
        "n_staves": job.n_staves,
        "is_unpitched": job.is_unpitched,
        "is_tab_pair": is_tab_pair,
        "tab_lines": int(getattr(job, "tab_lines", 0) or 0),
        "page_no": job.page_no,
        "system_idx": job.system_idx,
        "measures_expected": gms,
        "entry_state": entry_state,
        "time_sig_priors": job.time_signatures_prior,
    }
    if not is_tab_pair and not is_drum:
        ctx["anchor_hints_verify_on_image"] = [
            {
                "global_m": gm,
                "anchors": [
                    f"{a.get('pitch') or a.get('kind')}:{a.get('type')}"
                    for a in (m_anchors.get(gm) or [])[:24]
                ],
            }
            for gm in gms
        ]
    if bool(getattr(job, "contemporary_extension", False)):
        from app.step4_omr.vlm_reader import CONTEMPORARY_MUSICXML_PROMPT_ADDENDUM

        ctx["contemporary_extension"] = True
        lines.append(CONTEMPORARY_MUSICXML_PROMPT_ADDENDUM)
    lines.append("WINDOW_CONTEXT:")
    lines.append(json.dumps(ctx, ensure_ascii=False, separators=(",", ":")))
    return "\n".join(lines) + "\n"


def _format_measure_echo(m_obj: dict[str, Any]) -> str:
    """Format one saved measure into a full-element human-readable summary for 2nd-pass visual cross-check."""
    _DUR_SHORT = {
        "whole": "w", "half": "h", "quarter": "q", "eighth": "8",
        "16th": "16", "32nd": "32", "64th": "64",
    }
    gm = m_obj.get("global_m", "?")
    ts = m_obj.get("time_sig") or ""
    head = f"M{gm}" + (f"[{ts}]" if ts else "")
    bars = []
    if m_obj.get("left_barline"):
        bars.append(f"L:{m_obj['left_barline']}")
    if m_obj.get("right_barline"):
        bars.append(f"R:{m_obj['right_barline']}")
    if isinstance(m_obj.get("ending"), dict):
        ed = m_obj["ending"]
        bars.append(f"房{ed.get('number','?')}:{ed.get('type','?')}")
    if m_obj.get("measure_repeat"):
        bars.append(f"repeat%{m_obj['measure_repeat']}")
    if m_obj.get("multiple_rest"):
        bars.append(f"multiRest={m_obj['multiple_rest']}")

    parts = [head + ("(" + ",".join(bars) + ")" if bars else "")]

    # Attributes changes (mid-bar clefs / key changes)
    clefs_ch = []
    for ac in (m_obj.get("attributes_changes") or []):
        if isinstance(ac, dict) and ac.get("clef"):
            clefs_ch.append(f"s{ac.get('staff',1)}={ac['clef']}@{ac.get('at_event_idx',0)}")
    if clefs_ch:
        parts.append("换谱号[" + ",".join(clefs_ch) + "]")

    # Collect all directions (header_directions + measure directions + event directions_before/after)
    all_dirs: list[dict[str, Any]] = []
    for dk in ("header_directions", "directions"):
        for d in (m_obj.get(dk) or []):
            if isinstance(d, dict):
                all_dirs.append(d)

    harms = m_obj.get("harmonies") or []
    if harms:
        h_s = ",".join(f"{h.get('chord','?')}@{h.get('beat',1)}" for h in harms if isinstance(h, dict))
        if h_s:
            parts.append(f"和弦[{h_s}]")

    lyr_tokens: list[str] = []
    slur_starts = 0
    grace_cnt = 0
    artic_list: list[str] = []
    orn_list: list[str] = []
    for v in (m_obj.get("voices") or []):
        if not isinstance(v, dict):
            continue
        vid = v.get("voice", 1)
        st = v.get("default_staff", 1)
        evs = v.get("events") or []
        tokens: list[str] = []
        for ev in evs:
            if not isinstance(ev, dict):
                continue
            for edk in ("directions_before", "directions_after", "directions"):
                for d in (ev.get(edk) or []):
                    if isinstance(d, dict):
                        all_dirs.append(d)
            for sl in (ev.get("slurs") or []):
                if (isinstance(sl, dict) and sl.get("type") == "start") or (isinstance(sl, str) and sl.strip().lower() == "start"):
                    slur_starts += 1
            for ar in (ev.get("articulations") or []):
                if isinstance(ar, str) and ar.strip():
                    artic_list.append(ar.strip())
            for orn in (ev.get("ornaments") or []):
                if isinstance(orn, str) and orn.strip():
                    orn_list.append(orn.strip())
            if ev.get("grace"):
                grace_cnt += 1
            k = ev.get("kind") or "note"
            if k == "measure_rest":
                tokens.append("整小节休止")
                continue
            d_s = _DUR_SHORT.get(str(ev.get("type") or ""), str(ev.get("type") or "?"))
            dots = int(ev.get("dots") or 0)
            if dots:
                d_s += "." * dots
            if ev.get("tuplet"):
                tp = ev["tuplet"]
                if isinstance(tp, dict) and tp.get("actual"):
                    d_s += f"/t{tp['actual']}"
            if ev.get("grace"):
                d_s = "gr:" + d_s
            if k == "rest":
                tokens.append(f"休({d_s})")
                continue
            nh = ev.get("notehead")
            if isinstance(nh, dict):
                nh = nh.get("shape") or nh.get("value")
            nh_l = str(nh or "").strip().lower()
            s_num = ev.get("string")
            f_num = ev.get("fret")
            if s_num is not None:
                lbl = f"TAB({s_num}弦{'X' if f_num is None else str(f_num)+'品'})"
            elif ev.get("drum_piece"):
                lbl = str(ev["drum_piece"])
            elif nh_l == "slash":
                lbl = "斜线"
            else:
                lbl = str(ev.get("pitch") or ev.get("unpitched_display") or "?")
            if ev.get("accidental"):
                lbl += f"[{ev['accidental'][:3]}]"
            if ev.get("ties"):
                lbl += "~" + "/".join(str(t)[0] for t in ev["ties"])
            _tm, _tt = parse_tremolo(ev)
            if _tm is not None and not ev.get("chord"):
                lbl += f"[trem{_tm}:{_tt}]" if _tt != "single" else f"[trem{_tm}]"
            if ev.get("band_techniques"):
                lbl += "{" + ",".join(str(x) for x in ev["band_techniques"]) + "}"
            for ly in (ev.get("lyrics") or []):
                if isinstance(ly, dict) and ly.get("text"):
                    lyr_tokens.append(str(ly["text"]))
            if ev.get("chord") and tokens:
                prev = tokens[-1]
                if "(" in prev:
                    p_l, p_r = prev.rsplit("(", 1)
                    tokens[-1] = f"{p_l}+{lbl}({p_r}"
                else:
                    tokens[-1] = f"{prev}+{lbl}"
            else:
                tokens.append(f"{lbl}({d_s})")
        parts.append(f"v{vid}(s{st}): " + " ".join(tokens))

    # Summarize all non-note markings cleanly so weak model spots omissions at a glance
    mark_tags: list[str] = []
    dyns = [str(d.get("value") or d.get("text") or "") for d in all_dirs if d.get("type") == "dynamics"]
    wedges = [str(d.get("wedge_type") or d.get("value") or "") for d in all_dirs if d.get("type") == "wedge"]
    octs = [f"{d.get('shift_type','?')}{d.get('size',8)}" for d in all_dirs if d.get("type") == "octave_shift"]
    peds = [str(d.get("pedal_type") or d.get("value") or "start") for d in all_dirs if d.get("type") == "pedal"]
    words = [str(d.get("text") or "") for d in all_dirs if d.get("type") in ("words", "rehearsal") and d.get("text")]
    mets = [f"{d.get('beat_unit','q')}={d.get('per_minute','?')}" for d in all_dirs if d.get("type") == "metronome"]
    if octs:
        mark_tags.append("8va[" + ",".join(octs) + "]")
    if dyns:
        mark_tags.append("强弱[" + ",".join(dyns) + "]")
    if wedges:
        mark_tags.append("渐强弱[" + ",".join(wedges) + "]")
    if peds:
        mark_tags.append("踏板[" + ",".join(peds) + "]")
    if slur_starts:
        mark_tags.append(f"连音线×{slur_starts}")
    if artic_list:
        mark_tags.append("奏法[" + ",".join(artic_list[:6]) + "]")
    if orn_list:
        mark_tags.append("装饰[" + ",".join(orn_list[:4]) + "]")
    if grace_cnt:
        mark_tags.append(f"倚音×{grace_cnt}")
    if mets:
        mark_tags.append("速度[" + ",".join(mets) + "]")
    if words:
        mark_tags.append("文字[" + ",".join(words[:4]) + "]")
    if mark_tags:
        parts.append("记号{" + " ".join(mark_tags) + "}")
    if lyr_tokens:
        parts.append("歌词[" + " ".join(lyr_tokens[:16]) + "]")
    return " | ".join(parts)


def cmd_prepare(
    run_dir: Path,
    *,
    pages: str | None = None,
    force_4a: bool = False,
    profile: str = "standard",
    ignore_barline_suspect: bool = False,
) -> dict[str, Any]:
    prof_raw = str(profile or "").strip().lower()
    prof = prof_raw if prof_raw in ("standard", "precision", "workbuddy") else "standard"
    task_dir = _tasks_dir(run_dir)
    win_out_dir = _windows_dir(run_dir)
    task_dir.mkdir(parents=True, exist_ok=True)
    win_out_dir.mkdir(parents=True, exist_ok=True)

    _, step3, jobs = load_step4_jobs(run_dir, pages=pages or None)
    if not jobs:
        raise RuntimeError(f"未在 {run_dir} 中匹配到第 4 步切片单元（pages={pages!r}）")

    # Universal Step 3 barline_suspect guard: prevent skipping step3-fix
    # when Step 3 flagged an abnormally wide bar / missing barline (avoids merging 2 bars into 1!).
    if not ignore_barline_suspect and isinstance(step3, dict):
        selected_pages = {int(j.page_no) for j in jobs}
        suspect_systems: list[dict[str, Any]] = []
        for pg_d in (step3.get("pages") or []):
            if not isinstance(pg_d, dict):
                continue
            pno = int(pg_d.get("page_no") or 0)
            if pno not in selected_pages or pg_d.get("barline_skipped"):
                continue
            for si_idx, sys_d in enumerate(pg_d.get("systems") or [], start=1):
                if not isinstance(sys_d, dict):
                    continue
                if bool(sys_d.get("barline_suspect")) and not bool(sys_d.get("barline_ai_edited")) and not bool(sys_d.get("barline_user_edited")):
                    suspect_systems.append({
                        "page_no": pno,
                        "system_idx": int(sys_d.get("system_idx") or sys_d.get("system_index") or sys_d.get("sys_idx") or si_idx),
                        "reasons": list(sys_d.get("barline_suspect_reasons") or []),
                        "barline_xs": list(sys_d.get("barline_xs") or []),
                        "grid_image": pg_d.get("grid_image") or pg_d.get("barline_overlay_path") or pg_d.get("overlay_path"),
                    })
        if suspect_systems:
            return {
                "ok": False,
                "blocked_by_step3_barline_suspect": True,
                "run_dir": str(run_dir),
                "suspect_systems": suspect_systems,
                "message": (
                    f"Prepare blocked: Step 3 flagged {len(suspect_systems)} unresolved barline_suspect system(s) "
                    "(abnormally wide bar / likely missed barline). Inspect the Step 3 barline overlay image and run "
                    "`step3-fix` first so no bar is merged/lost; if visually confirmed accurate (e.g. genuine long cadenza), "
                    "repeat prepare with the same profile and --ignore-barline-suspect."
                ),
            }

    from app.step4_omr.schema import load_json_if_exists
    previous_plan = load_json_if_exists(task_dir / "manifest.json") or {}
    prior_4a = {} if previous_plan.get("layout_run_id") else load_json_if_exists(run_dir/"step4_omr"/"step4a_copista.json") or {}
    old_id = previous_plan.get("layout_run_id") or prior_4a.get("layout_run_id")
    if old_id and step3.get("layout_run_id") and old_id != step3["layout_run_id"]:
        # Keep the previous snapshot available, but out of the new manifest and lock map.
        import uuid
        archive = run_dir/"step4_omr"/"previous_layouts"/uuid.uuid4().hex
        archive.mkdir(parents=True)
        for folder in (win_out_dir,task_dir):
            folder.rename(archive/folder.name)
            folder.mkdir()
    max_bars = 2 if prof == "precision" else None
    s4a_doc, stats_4a = run_step4a(
        run_dir,
        jobs,
        force=force_4a,
        max_bars_per_window=max_bars,
        hide_tab_anchor_boxes=(prof in ("precision", "workbuddy")),
    )
    u_map = {u["unit_key"]: u for u in (s4a_doc.get("units") or []) if u.get("unit_key")}

    # For 'workbuddy' profile, render single-image near-square (<=920px) plates + cross-staff vertical meter strips
    # and sync them into step4a_copista.json so save/status/compile match 1:1 with zero mismatch.
    meter_strips: list[dict[str, Any]] = []
    meter_strip_by_gm: dict[int, str] = {}
    meter_candidates: dict[int, dict[str, Any]] = {}
    if prof != "workbuddy":
        meter_candidates = compute_cross_staff_meter_candidates(jobs, u_map)
        meter_strips = render_workbuddy_meter_strips(
            run_dir, jobs, u_map, run_dir/"step4_omr"/"meter_strips", meter_candidates=meter_candidates
        )
    if prof == "workbuddy":
        wb_dir = run_dir / "step4_omr" / "workbuddy_views"
        wb_macro_dir = run_dir / "step4_omr" / "workbuddy_macros"
        ms_dir = run_dir / "step4_omr" / "meter_strips"
        s4a_full = _load_s4a(run_dir)
        s4a_by_uk = {u["unit_key"]: u for u in (s4a_full.get("units") or []) if u.get("unit_key")}
        meter_candidates = compute_cross_staff_meter_candidates(jobs, s4a_by_uk)
        meter_strips = render_workbuddy_meter_strips(
            run_dir, jobs, s4a_by_uk, ms_dir, meter_candidates=meter_candidates
        )
        for ms_rec in meter_strips:
            for gm_ms in (ms_rec.get("measures") or []):
                meter_strip_by_gm[int(gm_ms)] = str(ms_rec["meter_strip_path"])
        updated_wb = False
        for j in jobs:
            u4a = u_map.get(j.unit_key)
            if not u4a:
                continue
            tier, _ = _classify_unit(j, u4a)
            if tier == "skip":
                continue
            m_anchors_u = {
                int(m.get("global_m") or 0): list(m.get("anchors") or [])
                for m in (u4a.get("measures") or [])
                if m.get("global_m") is not None
            }
            m_density_u = {
                int(m.get("global_m") or 0): (m.get("density") or {})
                for m in (u4a.get("measures") or [])
                if m.get("global_m") is not None
            }
            wb_wins = render_workbuddy_windows(
                j,
                u4a.get("staves_matched") or [],
                m_anchors_u,
                m_density_u,
                wb_dir,
            )
            rendered_sp_by_m = {
                int(mw["global_m"]): float(rw.get("rendered_sp") or 0.0)
                for rw in wb_wins
                for mw in (rw.get("measures_in_window") or [])
                if mw.get("global_m") is not None
            }
            macros_by_m = render_workbuddy_macro_views(
                j,
                u4a.get("staves_matched") or [],
                m_anchors_u,
                m_density_u,
                wb_macro_dir,
                rendered_sp_by_m=rendered_sp_by_m,
            )
            for rw in wb_wins:
                rw["recommended_tier"] = tier
                rw_macros: list[dict[str, Any]] = []
                for mw in (rw.get("measures_in_window") or []):
                    gm_mw = mw.get("global_m")
                    if gm_mw is not None and int(gm_mw) in macros_by_m:
                        rw_macros.extend(macros_by_m[int(gm_mw)])
                rw["macro_views"] = rw_macros
            u4a["reading_windows"] = wb_wins
            u4a["max_bars_per_window"] = "workbuddy"
            if j.unit_key in s4a_by_uk:
                s4a_by_uk[j.unit_key]["reading_windows"] = wb_wins
                s4a_by_uk[j.unit_key]["max_bars_per_window"] = "workbuddy"
            updated_wb = True
        if updated_wb:
            atomic_write_json(run_dir / "step4_omr" / "step4a_copista.json", s4a_full)

    manifest: list[dict[str, Any]] = []
    skipped_units: list[str] = []
    tier_counts = {"skip": 0, "simple": 0, "dense": 0}

    for j in jobs:
        u4a = u_map.get(j.unit_key) or {}
        tier, _ = _classify_unit(j, u4a)
        tier_counts[tier] = tier_counts.get(tier, 0) + 1
        if tier == "skip":
            skipped_units.append(j.unit_key)
            continue

        windows = u4a.get("reading_windows") or []
        m_anchors = {
            int(m.get("global_m") or 0): list(m.get("anchors") or [])
            for m in (u4a.get("measures") or [])
            if m.get("global_m") is not None
        }
        m_density = {
            int(m.get("global_m") or 0): (m.get("density") or {})
            for m in (u4a.get("measures") or [])
            if m.get("global_m") is not None
        }
        entry_state = _initial_entry_state(
            j,
            None,
            is_new_page=True,
            staves_matched=u4a.get("staves_matched") or [],
        )
        for wm in windows:
            wf = str(wm.get("window_file") or "")
            clean_p = str(wm.get("zoom_clean_path") or "")
            anch_p = str(wm.get("anchored_path") or "")
            wb_p = str(wm.get("workbuddy_path") or clean_p)
            if prof == "workbuddy":
                prompt_txt = _build_workbuddy_window_prompt(
                    j, wm, entry_state, m_anchors, m_density, staves_matched=u4a.get("staves_matched") or []
                )
            elif prof == "precision":
                prompt_txt = _build_precision_window_prompt(j, wm, entry_state, m_anchors, m_density)
            else:
                prompt_txt = _build_window_prompt(
                    j,
                    wm,
                    m_anchors,
                    entry_state,
                    dual_image=bool(clean_p and anch_p),
                    staves_matched=u4a.get("staves_matched") or [],
                    trust_mode="vlm_first",
                    m_density=m_density,
                )
            pt_file = task_dir / (_win_fname(j.unit_key, wf).replace(".json", ".prompt.txt"))
            prompt_txt += (
                "\nFINAL VISUAL PASS before save: read above and below EACH staff, including the edges. "
                "Keep short printed musical text verbatim (words), technique, tempo, tenuto, staccato, "
                "accents, dynamics, hairpins and slur endpoints. A wedge opening to the right is crescendo. "
                "Review rests against the image. Do not invent markings or copy neighbouring ones.\n"
            )
            pt_file.write_text(prompt_txt, encoding="utf-8")
            out_p = win_out_dir / _win_fname(j.unit_key, wf)
            gms_w = [int(mw["global_m"]) for mw in (wm.get("measures_in_window") or [])]

            # WorkBuddy pure empty whole-rest auto-skip:
            # On non-top, non-vocal, non-percussion/TAB staves, when EVERY bar in the window has 0 notes,
            # 0 mid-bar clefs, 0 slurs/ties, 0 accidentals, and 0 articulations/fermatas, auto-prefill
            # measure_rest JSON immediately so WorkBuddy/DeepSeek never wastes image reads on empty rests!
            auto_rest_filled = False
            if (
                prof == "workbuddy"
                and not out_p.is_file()
                and int(j.unit_idx) > 1
                and not j.is_unpitched
                and not bool(getattr(j, "is_tab_pair", False))
                and str(j.staff_type or "5-line").strip().lower() not in ("drum-kit", "tab", "1-line")
                and not is_vocal_job(j)
                and gms_w
            ):
                all_pure_rest = True
                for gm_r in gms_w:
                    d_r = m_density.get(gm_r) or {}
                    a_r = m_anchors.get(gm_r) or []
                    n_r = max(int(d_r.get("note_count") or 0), sum(1 for a in a_r if a.get("kind") == "note"))
                    if (
                        n_r > 0
                        or int(d_r.get("mid_bar_clef_count") or 0) > 0
                        or int(d_r.get("det_accid_count") or 0) > 0
                        or int(d_r.get("det_curve_count") or 0) > 0
                        or int(d_r.get("det_artic_count") or 0) > 0
                        or int(d_r.get("grace_count") or 0) > 0
                        or float(d_r.get("ink_ratio_corridor") or 0.0) >= 0.09
                    ):
                        all_pure_rest = False
                        break
                if all_pure_rest:
                    ts_by_b = {
                        int(t.get("bar_in_system") or 0): str(t.get("value") or "")
                        for t in (j.time_signatures_prior or [])
                        if t.get("value")
                    }
                    cur_ts_r = entry_state.get("time_sig") or next(iter(ts_by_b.values()), None)
                    rest_ms = []
                    for mw in (wm.get("measures_in_window") or []):
                        gm_r = int(mw["global_m"])
                        bis_r = int(mw.get("bar_in_system") or (gm_r - j.global_m_start + 1))
                        if bis_r in ts_by_b:
                            cur_ts_r = ts_by_b[bis_r]
                        rest_ms.append({
                            "global_m": gm_r,
                            "bar_in_system": bis_r,
                            "time_sig": cur_ts_r,
                            "attributes_changes": [],
                            "header_directions": [],
                            "voices": [
                                {
                                    "voice": 1 if st.staff_local_idx == 1 else (st.staff_local_idx - 1) * 4 + 1,
                                    "default_staff": st.staff_local_idx,
                                    "events": [{"kind": "measure_rest", "staff": st.staff_local_idx}],
                                }
                                for st in j.staves
                            ],
                            "_is_overlap": False,
                        })
                    atomic_write_json(
                        out_p,
                        {
                            "unit_key": j.unit_key,
                            "window_file": wf,
                            "global_m_start": gms_w[0],
                            "global_m_end": gms_w[-1],
                            "dual_image": False,
                            "tier": tier,
                            "enable_thinking": False,
                            "entry_state": entry_state,
                            "exit_state": entry_state,
                            "measures": rest_ms,
                            "model": "auto-local-rest",
                            "trust_mode": "vlm_first",
                            "truncated": False,
                            "reasoning": "",
                            "reasoning_tokens": 0,
                            "usage": {},
                            "elapsed_sec": 0.0,
                            "save_attempt": 1,
                            "save_needs_fix": False,
                            "save_issue_summary": {},
                            "unclosed_octave_shifts": [],
                        },
                    )
                    auto_rest_filled = True

            entry_rec: dict[str, Any] = {
                "page_no": j.page_no,
                "system_idx": j.system_idx,
                "unit_key": j.unit_key,
                "instrument": j.label_zh or j.canonical_instrument,
                "is_unpitched": j.is_unpitched,
                "track_ids": j.track_ids,
                "tier": tier,
                "window_file": wf,
                "measures": gms_w,
                "zoom_clean_path": clean_p,
                "anchored_path": anch_p,
                "prompt_path": str(pt_file),
                "out_path": str(out_p),
            }
            if prof == "workbuddy":
                entry_rec["view_image_path"] = wb_p
                entry_rec["macro_views"] = list(wm.get("macro_views") or [])
                entry_rec["meter_strip_path"] = meter_strip_by_gm.get(gms_w[0], "") if gms_w else ""
                entry_rec["width_px"] = wm.get("width_px")
                entry_rec["height_px"] = wm.get("height_px")
                entry_rec["rendered_sp"] = wm.get("rendered_sp")
                entry_rec["anchor_count"] = len(wm.get("anchor_ids") or [])
                entry_rec["auto_rest_skipped"] = auto_rest_filled
            manifest.append(entry_rec)

    skill_prompt_file = (
        PROJECT_ROOT / "app" / "step4_omr" / "prompts" / "step4_read_skill_precision.md"
        if prof in ("precision", "workbuddy")
        else PROJECT_ROOT / "app" / "step4_omr" / "prompts" / "step4_read_skill.md"
    )
    vision_probe = next(
        (w for w in manifest if int(w.get("anchor_count") or 0) >= 3 and not w.get("auto_rest_skipped")),
        next((w for w in manifest if not w.get("auto_rest_skipped")), None),
    )
    auto_rest_count = sum(1 for w in manifest if w.get("auto_rest_skipped"))
    key_clef_summary: list[dict[str, Any]] = []
    for j in jobs:
        u4a_k = u_map.get(j.unit_key) or {}
        for sm in (u4a_k.get("staves_matched") or []):
            if not isinstance(sm, dict):
                continue
            eff_f = sm.get("effective_key_fifths")
            if eff_f is None:
                eff_f = int(sm.get("prior_fifths") or 0)
            eff_c = str(sm.get("effective_clef") or sm.get("detected_clef") or sm.get("prior_clef") or "G2")
            pr_f = int(sm.get("prior_fifths") or 0)
            det_f = sm.get("detected_key_fifths")
            src_f = str(sm.get("key_fifths_source") or "step2_prior")
            needs_vc = (
                "visual_check" in src_f
                or (det_f is not None and int(det_f) != int(eff_f) and "consensus" not in src_f)
                or (sm.get("detected_clef") and str(sm.get("detected_clef")) != str(sm.get("prior_clef")))
            )
            key_clef_summary.append({
                "unit_key": j.unit_key,
                "track_id": (j.track_ids[0] if j.track_ids else ""),
                "instrument": j.canonical_instrument or j.label_zh,
                "staff": int(sm.get("staff_local_idx") or 1),
                "clef": eff_c,
                "key_fifths": int(eff_f),
                "prior_fifths": pr_f,
                "detected_key_fifths": det_f,
                "source": src_f,
                "status": "visual_check" if needs_vc else "ok",
            })

    manifest_path = task_dir / "manifest.json"
    atomic_write_json(
        manifest_path,
        {
            "run_dir": str(run_dir),
            "run_id": run_dir.name,
            "profile": prof,
            "max_bars_per_window": max_bars,
            "layout_run_id": step3.get("layout_run_id"),
            "pages_filter": pages or "",
            "skill_prompt_path": str(skill_prompt_file),
            "vision_probe_window": {
                "unit_key": vision_probe["unit_key"],
                "window_file": vision_probe["window_file"],
                "view_image_path": vision_probe.get("view_image_path") or vision_probe.get("zoom_clean_path"),
                "anchor_count": vision_probe.get("anchor_count", 0),
            } if vision_probe else None,
            "auto_rest_skipped_windows": auto_rest_count,
            "key_clef_summary": key_clef_summary,
            "meter_candidates": {f"M{gm}": rec for gm, rec in sorted(meter_candidates.items())},
            "meter_strips": meter_strips,
            "total": len(manifest),
            "tier_counts": tier_counts,
            "skipped_units": skipped_units,
            "windows": manifest,
        },
    )

    by_page: dict[int, dict[str, int]] = {}
    for w in manifest:
        b = by_page.setdefault(w["page_no"], {"total": 0, "done": 0, "pending": 0})
        b["total"] += 1
        if Path(w["out_path"]).is_file():
            b["done"] += 1
        else:
            b["pending"] += 1

    done_n = sum(v["done"] for v in by_page.values())
    return {
        "ok": True,
        "run_id": run_dir.name,
        "run_dir": str(run_dir),
        "profile": prof,
        "max_bars_per_window": max_bars,
        "manifest_path": str(manifest_path),
        "skill_prompt_path": str(skill_prompt_file),
        "step4a_stats": stats_4a,
        "tier_counts": tier_counts,
        "skipped_all_rest_units": len(skipped_units),
        "active_windows_total": len(manifest),
        "done_windows": done_n,
        "pending_windows": len(manifest) - done_n,
        "pages": [{"page_no": p, **by_page[p]} for p in sorted(by_page)],
    }


def cmd_set_meters(run_dir: Path, meter_json_or_path: str) -> dict[str, Any]:
    """Lock cross-staff verified page meter map (e.g. {'1':'4/4','2':'3/4','3':'4/4','4':'2/4'})
    into agent_tasks/meter_map.json and inject verified per-bar time_sig into every window prompt_path."""
    task_dir = _tasks_dir(run_dir)
    mp_path = task_dir / "manifest.json"
    if not mp_path.is_file():
        return {"ok": False, "error": "manifest.json not found — run prepare first"}

    p = Path(meter_json_or_path)
    raw = p.read_text(encoding="utf-8") if p.is_file() else meter_json_or_path
    parsed = extract_json_object(raw)
    meter_map: dict[int, str] = {}
    concert_fifths_ovr: int | None = None
    key_overrides: dict[str, int] = {}
    clef_overrides: dict[str, str] = {}
    for k, v in parsed.items():
        kl = str(k).strip().lower()
        if kl == "concert_fifths" and v is not None:
            try:
                concert_fifths_ovr = int(v)
            except (TypeError, ValueError):
                pass
            continue
        if kl == "key_overrides" and isinstance(v, dict):
            for ok, ov in v.items():
                try:
                    key_overrides[str(ok).strip()] = int(ov)
                except (TypeError, ValueError):
                    pass
            continue
        if kl == "clef_overrides" and isinstance(v, dict):
            for ok, ov in v.items():
                if str(ov or "").strip():
                    clef_overrides[str(ok).strip()] = str(ov).strip()
            continue
        ks = re.sub(r"^[Mm]", "", str(k).strip())
        if ks.isdigit() and str(v or "").strip():
            _val_m = str(v).strip()
            if _val_m.lower() in ("unmeasured", "free", "cadenza"):
                _val_m = "unmeasured"
            meter_map[int(ks)] = _val_m
    if not meter_map:
        raise ValueError("meter_map 为空，请提供如 {\"1\":\"4/4\",\"2\":\"3/4\"} 的 JSON")

    atomic_write_json(task_dir / "meter_map.json", {str(k): v for k, v in sorted(meter_map.items())})

    manifest = json.loads(mp_path.read_text(encoding="utf-8"))
    s4a_doc: dict[str, Any] | None = None
    s4a_by_uk: dict[str, dict[str, Any]] = {}
    jobs_by_uk: dict[str, Any] = {}
    try:
        s4a_doc = _load_s4a(run_dir)
        s4a_by_uk = {u["unit_key"]: u for u in (s4a_doc.get("units") or []) if u.get("unit_key")}
        _, _, all_jobs = load_step4_jobs(run_dir)
        jobs_by_uk = {j.unit_key: j for j in all_jobs}
    except Exception:
        pass

    # Optional Phase 0.5 key/clef lock overrides: recompute anchor pitch_draft + re-render wb views (prompts rebuild once below!)
    key_clef_updated_units = 0
    rebuilt_uks: set[str] = set()
    if (concert_fifths_ovr is not None or key_overrides or clef_overrides) and s4a_doc is not None and jobs_by_uk:
        from app.step4_omr.copista_draft import (
            _chromatic_to_fifths_delta,
            _unit_transposition_info,
            _wrap_fifths,
            recompute_unit_anchor_pitches,
        )
        wb_dir = run_dir / "step4_omr" / "workbuddy_views"
        prof_cur = str(manifest.get("profile") or "workbuddy")
        s4a_dirty_kc = False
        for uk, u4a_k in s4a_by_uk.items():
            j_k = jobs_by_uk.get(uk)
            if not j_k or j_k.is_unpitched:
                continue
            tid_k = str((j_k.track_ids[0] if j_k.track_ids else "") or "")
            wks_k, chrom_k = _unit_transposition_info(j_k)
            delta_k = _chromatic_to_fifths_delta(chrom_k)
            eff_f_map: dict[int, int] = {}
            eff_c_map: dict[int, str] = {}
            u_changed = False
            for sm in (u4a_k.get("staves_matched") or []):
                if not isinstance(sm, dict):
                    continue
                st_i = int(sm.get("staff_local_idx") or 1)
                cur_f = sm.get("effective_key_fifths")
                if cur_f is None:
                    cur_f = int(sm.get("prior_fifths") or 0)
                cur_c = str(sm.get("effective_clef") or sm.get("detected_clef") or sm.get("prior_clef") or "G2")
                new_f = int(cur_f)
                new_c = cur_c
                if concert_fifths_ovr is not None and wks_k:
                    cand_w = _wrap_fifths(concert_fifths_ovr - delta_k)
                    if -7 <= cand_w <= 7:
                        new_f = cand_w
                for key_probe in (f"{uk}:S{st_i}", uk, f"{tid_k}:S{st_i}", tid_k):
                    if key_probe and key_probe in key_overrides:
                        new_f = int(key_overrides[key_probe])
                    if key_probe and key_probe in clef_overrides:
                        new_c = str(clef_overrides[key_probe])
                if new_f != int(cur_f):
                    sm["effective_key_fifths"] = new_f
                    sm["key_fifths_source"] = "phase05_override"
                    u_changed = True
                if new_c != cur_c:
                    sm["effective_clef"] = new_c
                    u_changed = True
                eff_f_map[st_i] = new_f
                eff_c_map[st_i] = new_c
            if u_changed:
                recompute_unit_anchor_pitches(u4a_k, eff_f_map, eff_c_map)
                s4a_dirty_kc = True
                rebuilt_uks.add(uk)
                key_clef_updated_units += 1
                if prof_cur == "workbuddy" and str(u4a_k.get("recommended_tier") or "") != "skip":
                    m_anc_k = {
                        int(m.get("global_m") or 0): list(m.get("anchors") or [])
                        for m in (u4a_k.get("measures") or [])
                        if m.get("global_m") is not None
                    }
                    m_den_k = {
                        int(m.get("global_m") or 0): (m.get("density") or {})
                        for m in (u4a_k.get("measures") or [])
                        if m.get("global_m") is not None
                    }
                    wb_wins_k = render_workbuddy_windows(j_k, u4a_k.get("staves_matched") or [], m_anc_k, m_den_k, wb_dir)
                    u4a_k["reading_windows"] = wb_wins_k
        if s4a_dirty_kc:
            atomic_write_json(run_dir / "step4_omr" / "step4a_copista.json", s4a_doc)

    # Local deterministic fine-grained focus mode for high-density 2-staff / 3-staff WorkBuddy windows:
    # Runs 100% locally (zero AI decision) right after meter_map is locked:
    #  - Dense multi-staff bars with independent full-beat hands -> auto-split into S1 / S2 [/ S3] focus sub-windows
    #    with enlarged (sp ~16-20px) labeled beat-strip plates + dimmed adjacent staff + vertical beat lines!
    #  - Dense multi-staff bars with cross-staff beaming / cadenza -> stay united, upgrade to HD labeled beat-strip plates!
    fine_grained_summary: list[dict[str, Any]] = []
    manifest_rebuilt = False
    if str(manifest.get("profile") or "").strip().lower() == "workbuddy" and s4a_doc is not None and jobs_by_uk:
        import cv2
        import numpy as _np_fg

        focus_dir = run_dir / "step4_omr" / "workbuddy_views"
        new_manifest_windows: list[dict[str, Any]] = []
        s4a_fg_dirty = False
        _gray_cache_fg: dict[str, Any] = {}
        for w in (manifest.get("windows") or []):
            uk = str(w.get("unit_key") or "")
            gms = [int(x) for x in (w.get("measures") or [])]
            u4a = s4a_by_uk.get(uk)
            j_obj = jobs_by_uk.get(uk)
            if (
                not u4a
                or j_obj is None
                or int(j_obj.n_staves or 1) < 2
                or len(gms) != 1
                or w.get("focus_staff") is not None
                or w.get("fine_grained_mode") is not None
            ):
                new_manifest_windows.append(w)
                continue
            gm_fg = gms[0]
            ts_fg = str(meter_map.get(gm_fg) or "").strip()
            is_unm_fg = (ts_fg.lower() == "unmeasured")
            pt_fg = _parse_meter_fraction(ts_fg) if (ts_fg and not is_unm_fg) else None
            bar_q_fg = float(pt_fg[2]) if pt_fg else None
            m_rec_fg = next((m for m in (u4a.get("measures") or []) if int(m.get("global_m") or 0) == gm_fg), None)
            if not m_rec_fg:
                new_manifest_windows.append(w)
                continue
            c_path_fg = str(j_obj.clean_path or "")
            if c_path_fg not in _gray_cache_fg:
                _g_tmp = None
                if c_path_fg and Path(c_path_fg).is_file():
                    try:
                        _g_tmp = cv2.imdecode(_np_fg.fromfile(c_path_fg, dtype=_np_fg.uint8), cv2.IMREAD_GRAYSCALE)
                    except Exception:
                        _g_tmp = None
                _gray_cache_fg[c_path_fg] = _g_tmp
            gray_fg = _gray_cache_fg[c_path_fg]
            st_matched_fg = u4a.get("staves_matched") or []
            norm_ancs_fg = _normalize_polyphonic_bar_anchors(
                gm_fg,
                list(m_rec_fg.get("anchors") or []),
                bar_q=bar_q_fg,
                is_unmeasured=is_unm_fg,
                clean_gray=gray_fg,
                staves_matched=st_matched_fg,
            )
            dec = decide_fine_grained_staff_split(
                j_obj,
                gm_fg,
                norm_ancs_fg,
                st_matched_fg,
                bar_q=bar_q_fg,
                is_unmeasured=is_unm_fg,
                clean_gray=gray_fg,
            )
            mode_fg = str(dec.get("mode") or "normal")
            if mode_fg == "normal":
                new_manifest_windows.append(w)
                continue

            wf_orig = str(w.get("window_file") or "")
            rw_list = u4a.get("reading_windows") or []
            rw_idx = next((idx_r for idx_r, rw in enumerate(rw_list) if str(rw.get("window_file") or "") == wf_orig), None)
            if rw_idx is None:
                new_manifest_windows.append(w)
                continue
            rw_orig = rw_list[rw_idx]

            if mode_fg == "paired_focus":
                plates_p = render_workbuddy_focus_plates(
                    j_obj,
                    gm_fg,
                    norm_ancs_fg,
                    st_matched_fg,
                    focus_dir,
                    focus_staff=None,
                    paired_focus=True,
                    beat_xs=dec.get("beat_xs") or [],
                )
                if plates_p:
                    b_guides = dec.get("beat_guide_by_staff") or {}
                    merged_guide: list[dict[str, Any]] = []
                    for st_k, rows_k in sorted(b_guides.items()):
                        for r_k in (rows_k or []):
                            if isinstance(r_k, dict):
                                merged_guide.append({"staff": int(st_k), **r_k})
                    rw_orig["fine_grained_mode"] = "paired_focus"
                    rw_orig["view_image_path"] = plates_p[0]["path"]
                    rw_orig["width_px"] = plates_p[0]["width_px"]
                    rw_orig["height_px"] = plates_p[0]["height_px"]
                    rw_orig["rendered_sp"] = plates_p[0]["rendered_sp"]
                    rw_orig["macro_views"] = plates_p[1:]
                    if merged_guide:
                        rw_orig["cross_staff_beat_guide"] = merged_guide
                    else:
                        rw_orig.pop("cross_staff_beat_guide", None)
                    w["fine_grained_mode"] = "paired_focus"
                    w["view_image_path"] = plates_p[0]["path"]
                    w["rendered_sp"] = plates_p[0]["rendered_sp"]
                    w["macro_views"] = plates_p[1:]
                    if merged_guide:
                        w["cross_staff_beat_guide"] = merged_guide
                    else:
                        w.pop("cross_staff_beat_guide", None)
                    s4a_fg_dirty = True
                    manifest_rebuilt = True
                    fine_grained_summary.append({
                        "unit_key": uk,
                        "global_m": gm_fg,
                        "mode": "paired_focus",
                        "reason": dec.get("reason"),
                        "plates": [p["path"] for p in plates_p],
                        "rendered_sp": plates_p[0]["rendered_sp"],
                    })
            elif mode_fg == "staff_split":
                sub_manifest_ws: list[dict[str, Any]] = []
                sub_rws: list[dict[str, Any]] = []
                b_guides = dec.get("beat_guide_by_staff") or {}
                for st_f in (dec.get("staves") or []):
                    plates_s = render_workbuddy_focus_plates(
                        j_obj,
                        gm_fg,
                        norm_ancs_fg,
                        st_matched_fg,
                        focus_dir,
                        focus_staff=int(st_f),
                        beat_xs=dec.get("beat_xs") or [],
                    )
                    if not plates_s:
                        continue
                    stem_orig = Path(wf_orig).stem
                    wf_sub = f"{stem_orig}_S{st_f}.jpg"
                    pt_sub = task_dir / f"{uk}__{Path(wf_sub).stem}.prompt.txt"
                    out_sub = _windows_dir(run_dir) / _win_fname(uk, wf_sub)
                    rw_sub = dict(rw_orig)
                    rw_sub["window_file"] = wf_sub
                    rw_sub["focus_staff"] = int(st_f)
                    rw_sub["fine_grained_mode"] = "staff_split"
                    rw_sub["view_image_path"] = plates_s[0]["path"]
                    rw_sub["width_px"] = plates_s[0]["width_px"]
                    rw_sub["height_px"] = plates_s[0]["height_px"]
                    rw_sub["rendered_sp"] = plates_s[0]["rendered_sp"]
                    rw_sub["macro_views"] = plates_s[1:]
                    if b_guides.get(int(st_f)):
                        rw_sub["cross_staff_beat_guide"] = b_guides[int(st_f)]
                    else:
                        rw_sub.pop("cross_staff_beat_guide", None)

                    w_sub = dict(w)
                    w_sub["window_file"] = wf_sub
                    w_sub["focus_staff"] = int(st_f)
                    w_sub["fine_grained_mode"] = "staff_split"
                    w_sub["view_image_path"] = plates_s[0]["path"]
                    w_sub["rendered_sp"] = plates_s[0]["rendered_sp"]
                    w_sub["macro_views"] = plates_s[1:]
                    w_sub["prompt_path"] = str(pt_sub)
                    w_sub["out_path"] = str(out_sub)
                    if b_guides.get(int(st_f)):
                        w_sub["cross_staff_beat_guide"] = b_guides[int(st_f)]
                    else:
                        w_sub.pop("cross_staff_beat_guide", None)
                    # Seed placeholder file so the prompt-update loop below rebuilds it cleanly
                    pt_sub.write_text("", encoding="utf-8")
                    sub_rws.append(rw_sub)
                    sub_manifest_ws.append(w_sub)
                if len(sub_manifest_ws) >= 2:
                    rw_list[rw_idx : rw_idx + 1] = sub_rws
                    u4a["reading_windows"] = rw_list
                    new_manifest_windows.extend(sub_manifest_ws)
                    old_pt = Path(str(w.get("prompt_path") or ""))
                    if old_pt.is_file():
                        try:
                            old_pt.unlink()
                        except Exception:
                            pass
                    s4a_fg_dirty = True
                    manifest_rebuilt = True
                    fine_grained_summary.append({
                        "unit_key": uk,
                        "global_m": gm_fg,
                        "mode": "staff_split",
                        "reason": dec.get("reason"),
                        "staves": dec.get("staves"),
                        "sub_windows": [x["window_file"] for x in sub_manifest_ws],
                        "rendered_sp": [x["rendered_sp"] for x in sub_manifest_ws],
                    })
                    continue
            elif mode_fg == "united_hd":
                plates_u = render_workbuddy_focus_plates(
                    j_obj,
                    gm_fg,
                    norm_ancs_fg,
                    st_matched_fg,
                    focus_dir,
                    focus_staff=None,
                    beat_xs=dec.get("beat_xs") or [],
                )
                if plates_u:
                    rw_orig["fine_grained_mode"] = "united_hd"
                    rw_orig["view_image_path"] = plates_u[0]["path"]
                    rw_orig["width_px"] = plates_u[0]["width_px"]
                    rw_orig["height_px"] = plates_u[0]["height_px"]
                    rw_orig["rendered_sp"] = plates_u[0]["rendered_sp"]
                    rw_orig["macro_views"] = plates_u[1:]
                    w["fine_grained_mode"] = "united_hd"
                    w["view_image_path"] = plates_u[0]["path"]
                    w["rendered_sp"] = plates_u[0]["rendered_sp"]
                    w["macro_views"] = plates_u[1:]
                    s4a_fg_dirty = True
                    manifest_rebuilt = True
                    fine_grained_summary.append({
                        "unit_key": uk,
                        "global_m": gm_fg,
                        "mode": "united_hd",
                        "reason": dec.get("reason"),
                        "plates": [p["path"] for p in plates_u],
                        "rendered_sp": plates_u[0]["rendered_sp"],
                    })
            new_manifest_windows.append(w)

        if s4a_fg_dirty:
            manifest["windows"] = new_manifest_windows
            manifest["total_windows"] = len(new_manifest_windows)
            atomic_write_json(mp_path, manifest)
            atomic_write_json(run_dir / "step4_omr" / "step4a_copista.json", s4a_doc)

    updated = 0
    rhythm_hints_added = 0
    manifest_macro_dirty = False
    for w in manifest.get("windows") or []:
        pt_p = Path(str(w.get("prompt_path") or ""))
        if not pt_p.is_file():
            continue
        gms = [int(x) for x in (w.get("measures") or [])]
        uk = str(w.get("unit_key") or "")
        bar_meters = [f"M{gm}={meter_map[gm]}" for gm in gms if gm in meter_map]
        if not bar_meters and uk not in rebuilt_uks:
            continue
        txt = pt_p.read_text(encoding="utf-8")
        # Remove ALL old locked meter banners & rhythm math banners cleanly (even if set-meters is re-run)
        txt = re.sub(r"^(?:【已锁定全总谱跨声部拍号基准[^\n]*\n)+", "", txt)
        txt = re.sub(r"^(?:【单声部连音算术参考[^\n]*\n)+", "", txt)
        has_unm_in_win = any(meter_map.get(gm) == "unmeasured" for gm in gms)
        unm_note = (
            "；标为 unmeasured 的小节为无拍号自由华彩，JSON 中设 \"unmeasured\":true 并完整保留全部音符与印刷时值，豁免固定拍号校验，严禁删音凑拍！"
            if has_unm_in_win
            else ""
        )
        banner = (
            "【已锁定全总谱跨声部拍号基准（严禁再猜拍号）】" + "、".join(bar_meters) + f"（所有声部共享此拍号，写 JSON 时每小节 time_sig 严格按此填写{unm_note}）\n"
            if bar_meters
            else ""
        )
        # Inject exact single-voice Fraction excess-beat hint ONLY for 1-staff, 1-voice tuplet bars (or focus_staff!)
        u4a = s4a_by_uk.get(uk) or {}
        j_obj = jobs_by_uk.get(uk)
        _f_st_w = int(w["focus_staff"]) if w.get("focus_staff") is not None else None
        math_hints: list[str] = []
        _cs_guided_staves = {
            int(r["staff"])
            for r in (w.get("cross_staff_beat_guide") or [])
            if isinstance(r, dict) and r.get("staff") is not None
        }
        _has_any_cs_guide = bool(w.get("cross_staff_beat_guide"))
        if u4a and j_obj is not None and not (_has_any_cs_guide and (_f_st_w is not None or len(_cs_guided_staves) >= 1)):
            m_map_u = {int(m.get("global_m") or 0): m for m in (u4a.get("measures") or []) if m.get("global_m") is not None}
            for gm in gms:
                ts_m = meter_map.get(gm)
                m_rec = m_map_u.get(gm)
                if ts_m and ts_m != "unmeasured" and m_rec:
                    _anc_h = list(m_rec.get("anchors") or [])
                    if _f_st_w is not None:
                        _anc_h = [a for a in _anc_h if int(a.get("staff") or 1) == _f_st_w]
                    h = _single_voice_tuplet_math_hint(
                        gm,
                        ts_m,
                        _anc_h,
                        dict(m_rec.get("density") or {}),
                        n_staves=int(j_obj.n_staves or 1),
                        is_unpitched=bool(j_obj.is_unpitched),
                        is_tab_pair=bool(getattr(j_obj, "is_tab_pair", False)),
                    )
                    if h:
                        math_hints.append(h)
        if math_hints:
            banner += "【单声部连音算术参考】" + " ".join(math_hints) + "\n"
            rhythm_hints_added += 1
        # Rebuild WorkBuddy window prompts with the locked meter_map so polyphonic stem unification,
        # shared-rest cloning, over-budget 3-beam 32nd upgrades, intra-system clef carryover, and
        # unmeasured cross-staff interleaving all synchronize across header, text draft & JSON skeleton!
        if str(manifest.get("profile") or "").strip().lower() == "workbuddy" and u4a and j_obj is not None:
            try:
                _m_anc_u = {
                    int(m.get("global_m") or 0): list(m.get("anchors") or [])
                    for m in (u4a.get("measures") or [])
                    if m.get("global_m") is not None
                }
                _m_den_u = {
                    int(m.get("global_m") or 0): (m.get("density") or {})
                    for m in (u4a.get("measures") or [])
                    if m.get("global_m") is not None
                }
                _wf_u = str(w.get("window_file") or "")
                _wm_u = next((rw for rw in (u4a.get("reading_windows") or []) if str(rw.get("window_file") or "") == _wf_u), None)
                if _wm_u:
                    _wm_u_eff = dict(_wm_u)
                    if not _wm_u_eff.get("macro_views") and w.get("macro_views"):
                        _wm_u_eff["macro_views"] = list(w["macro_views"])
                    _est_u = _initial_entry_state(j_obj, None, is_new_page=True, staves_matched=u4a.get("staves_matched") or [])
                    txt = _build_workbuddy_window_prompt(
                        j_obj,
                        _wm_u_eff,
                        _est_u,
                        _m_anc_u,
                        _m_den_u,
                        staves_matched=u4a.get("staves_matched") or [],
                        meter_map=meter_map,
                        focus_staff=_f_st_w,
                        cross_staff_beat_guide=w.get("cross_staff_beat_guide"),
                        overbeat_macro_dir=run_dir / "step4_omr" / "workbuddy_macros",
                    )
                    if _wm_u_eff.get("macro_views") != w.get("macro_views"):
                        w["macro_views"] = list(_wm_u_eff.get("macro_views") or [])
                        manifest_macro_dirty = True
            except Exception:
                pass
        if '{"measures":[' in txt:
            _new_lines: list[str] = []
            for _ln in txt.splitlines():
                if _ln.startswith('{"measures":['):
                    try:
                        _sk = json.loads(_ln)
                        if isinstance(_sk, dict) and isinstance(_sk.get("measures"), list):
                            for _ms in _sk["measures"]:
                                if isinstance(_ms, dict):
                                    _gm_s = int(_ms.get("global_m") or 0)
                                    if _gm_s in meter_map:
                                        if meter_map[_gm_s] == "unmeasured":
                                            _ms["unmeasured"] = True
                                            if str(_ms.get("time_sig") or "").strip().lower() == "unmeasured":
                                                _ms.pop("time_sig", None)
                                        else:
                                            _ms["time_sig"] = meter_map[_gm_s]
                                            _ms.pop("unmeasured", None)
                            _ln = json.dumps(_sk, ensure_ascii=False, separators=(",", ":"))
                    except Exception:
                        pass
                _new_lines.append(_ln)
            txt = "\n".join(_new_lines) + ("\n" if txt.endswith("\n") else "")
        pt_p.write_text(banner + txt, encoding="utf-8")
        updated += 1

    if manifest_macro_dirty:
        atomic_write_json(mp_path, manifest)

    # Also update time_sig inside auto-skipped rest windows so their meters match 100%!
    win_out_dir = _windows_dir(run_dir)
    if win_out_dir.is_dir():
        for fp in win_out_dir.glob("*.json"):
            try:
                doc = json.loads(fp.read_text(encoding="utf-8"))
            except Exception:
                continue
            if doc.get("model") != "auto-local-rest":
                continue
            changed = False
            for m_obj in doc.get("measures") or []:
                gm = int(m_obj.get("global_m") or 0)
                if gm in meter_map:
                    if meter_map[gm] == "unmeasured":
                        if not m_obj.get("unmeasured"):
                            m_obj["unmeasured"] = True
                            changed = True
                    elif m_obj.get("time_sig") != meter_map[gm]:
                        m_obj["time_sig"] = meter_map[gm]
                        m_obj.pop("unmeasured", None)
                        changed = True
            if changed:
                atomic_write_json(fp, doc)

    # Cross-check unprinted-meter pages against cross-staff Copista raw duration-sum consensus
    # (prevents blindly defaulting to 4/4 on isolated mid-score 12/8 or 3/2 pages!)
    mc_map = manifest.get("meter_candidates") if isinstance(manifest.get("meter_candidates"), dict) else {}
    meter_mismatch_warnings: list[str] = []
    for gm, ts_sub in sorted(meter_map.items()):
        mc = mc_map.get(f"M{gm}") or {}
        if ts_sub == "unmeasured":
            continue
        parsed_sub = _parse_meter_fraction(ts_sub)
        if not parsed_sub:
            continue
        sub_q = float(parsed_sub[2])
        if isinstance(mc, dict) and mc.get("cadenza_suspect"):
            _c_est_q = float(mc.get("cadenza_est_q") or 0.0)
            _c_sv_q = float(mc.get("cadenza_max_sv_q") or 0.0)
            _c_nn = int(mc.get("cadenza_max_notes") or 0)
            _c_sb = int(mc.get("cadenza_sys_bars") or 1)
            if (_c_sb == 1 and _c_nn >= 45 and _c_est_q >= sub_q * 1.45) or (
                meter_map.get(gm - 1) == "unmeasured" and _c_nn >= 4 and _c_sv_q <= sub_q * 0.55 and _c_est_q <= sub_q * 0.65
            ):
                meter_mismatch_warnings.append(
                    f"M{gm}: {mc.get('cadenza_reason') or '疑似无拍号自由华彩'}，你锁定的 {ts_sub}({sub_q:g}拍) 与底稿总时值悬殊；"
                    f"请核对原图确认 M{gm} 是否为无拍号自由华彩（如无常规小节线的快速经过句/华彩收尾），若是请在 _tmp_meters.json 改为 \"unmeasured\" 并重跑 1 次 set-meters（避免写音时被迫删音凑拍）！"
                )
                continue
        if not isinstance(mc, dict) or int(mc.get("total_votes") or 0) > 0:
            continue
        inf_q = mc.get("inferred_bar_q")
        if inf_q is None:
            continue
        inf_qf = float(inf_q)
        if abs(sub_q - inf_qf) < 0.5:
            continue
        q_votes_map = mc.get("page_raw_q_votes") or mc.get("raw_q_votes") or {}
        sub_votes = int(q_votes_map.get(f"{sub_q:g}") or 0)
        inf_votes = int(q_votes_map.get(f"{inf_qf:g}") or mc.get("inferred_bar_q_votes") or 0)
        if inf_votes >= 3 and (sub_votes == 0 or inf_votes >= 3 * sub_votes):
            sugs = "/".join(list(mc.get("suggested_meters_from_duration") or [])[:3]) or f"{inf_qf:g}拍对应拍号"
            meter_mismatch_warnings.append(
                f"M{gm}: 本页无印刷拍号，你锁定的 {ts_sub}({sub_q:g}拍) 在跨声部底稿仅 {sub_votes} 处匹配，"
                f"但有 {inf_votes} 处底稿时值正好等于 {inf_qf:g} 拍（候选 {sugs}）；请核对音符分组并修正 _tmp_meters.json 后重跑 1 次 set-meters！"
            )

    # Also flag isolated single-bar unprinted meter flips (e.g. M15=3/8 -> M16=2/4 -> M17=3/8 with 0 printed time-sig votes)
    sorted_gms = sorted(meter_map.keys())
    for idx_gm in range(1, len(sorted_gms) - 1):
        gm_prev, gm_cur, gm_next = sorted_gms[idx_gm - 1], sorted_gms[idx_gm], sorted_gms[idx_gm + 1]
        if gm_cur != gm_prev + 1 or gm_next != gm_cur + 1:
            continue
        ts_p, ts_c, ts_n = meter_map[gm_prev], meter_map[gm_cur], meter_map[gm_next]
        if "unmeasured" in (ts_p, ts_c, ts_n):
            continue
        if ts_p == ts_n and ts_c != ts_p:
            mc_c = mc_map.get(f"M{gm_cur}") or {}
            if not isinstance(mc_c, dict) or int(mc_c.get("total_votes") or 0) == 0:
                meter_mismatch_warnings.append(
                    f"M{gm_cur}: 前后小节 M{gm_prev}/M{gm_next} 均为 {ts_p}，且 M{gm_cur} 未检出印刷拍号，你却把孤立单小节锁为 {ts_c}；"
                    f"请核对原图确认 M{gm_cur} 是否实际仍为 {ts_p}，如误判请改回 {ts_p} 并重跑 1 次 set-meters！"
                )

    res_out: dict[str, Any] = {
        "ok": True,
        "locked_measures": len(meter_map),
        "prompts_updated": updated,
        "key_clef_updated_units": key_clef_updated_units,
        "meter_map": {f"M{k}": v for k, v in sorted(meter_map.items())},
    }
    if manifest_rebuilt:
        res_out["manifest_rebuilt"] = True
        res_out["fine_grained_windows"] = fine_grained_summary
        res_out["next_action"] = "高密多谱表小节已由本地自动切分为精细聚焦子窗并刷新 manifest.json；请重新读取 manifest.json 按最新窗口顺序逐窗审校！"
    if meter_mismatch_warnings:
        res_out["needs_meter_recheck"] = True
        res_out["meter_mismatch_warnings"] = meter_mismatch_warnings[:8]
    return res_out


def cmd_review_sheet(run_dir: Path, *, max_tiles: int = 2) -> dict[str, Any]:
    """Stitch up to max_tiles unresolved (save_needs_fix) windows into ONE crisp diagnostic JPEG (<=920px wide)
    so WorkBuddy/DeepSeek can inspect & fix all residual warnings in a single focused review pass."""
    from PIL import Image, ImageDraw, ImageFont

    task_dir = _tasks_dir(run_dir)
    win_out_dir = _windows_dir(run_dir)
    mp_path = task_dir / "manifest.json"
    if not mp_path.is_file():
        return {"ok": False, "error": "manifest.json not found — run prepare first"}

    manifest = json.loads(mp_path.read_text(encoding="utf-8"))
    win_map = {
        f"{w['unit_key']}::{w['window_file']}": w
        for w in (manifest.get("windows") or [])
    }

    flagged: list[dict[str, Any]] = []
    if win_out_dir.is_dir():
        for fp in sorted(win_out_dir.glob("*.json")):
            try:
                doc = json.loads(fp.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not doc.get("save_needs_fix"):
                continue
            k = f"{doc.get('unit_key')}::{doc.get('window_file')}"
            wm = win_map.get(k) or {}
            img_p = str(wm.get("view_image_path") or wm.get("zoom_clean_path") or "")
            if img_p and Path(img_p).is_file():
                # Grant 1 focused rescue save budget for windows that exhausted 3 saves with residual alerts (e.g. note drop)
                _rescue_granted = False
                if int(doc.get("save_attempt") or 1) >= 3 and not doc.get("review_rescue_used"):
                    doc["review_rescue_granted"] = True
                    atomic_write_json(fp, doc)
                    _rescue_granted = True
                # Attach any existing Level C fix crops for this window's measures so the model sees them directly
                _c_crops_found: list[str] = []
                _wb_mdir = run_dir / "step4_omr" / "workbuddy_macros"
                if _wb_mdir.is_dir():
                    _uk_f = str(doc.get("unit_key") or "")
                    _gms_f = [
                        int(m.get("global_m") or 0)
                        for m in (doc.get("measures") or [])
                        if isinstance(m, dict) and m.get("global_m") is not None
                    ]
                    for _gm_f in _gms_f:
                        for _cfp in sorted(_wb_mdir.glob(f"{_uk_f}_m{_gm_f:03d}_*_c*.jpg")):
                            _c_crops_found.append(str(_cfp))
                flagged.append({
                    "unit_key": doc.get("unit_key"),
                    "window_file": doc.get("window_file"),
                    "save_attempt": int(doc.get("save_attempt") or 1),
                    "review_rescue_granted": _rescue_granted,
                    "issues": doc.get("save_issue_summary") or {},
                    "image_path": img_p,
                    "level_c_fix_views": _c_crops_found[:4],
                    "prompt_path": wm.get("prompt_path") or "",
                })

    if not flagged:
        return {"ok": True, "flagged_count": 0, "sheets": [], "message": "全部已保存窗口零残余告警，无需拼图复核，可直接 compile。"}

    try:
        f_hdr = ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc", 22)
    except Exception:
        f_hdr = ImageFont.load_default()

    sheets: list[dict[str, Any]] = []
    max_w = 920
    hdr_h = 38
    pad = 12
    per_sheet = max(1, int(max_tiles))
    for si in range(0, len(flagged), per_sheet):
        chunk = flagged[si : si + per_sheet]
        tiles: list[tuple[dict[str, Any], Image.Image]] = []
        tot_h = pad
        for item in chunk:
            im = Image.open(item["image_path"]).convert("RGB")
            if im.width > max_w - 2 * pad:
                sc = (max_w - 2 * pad) / float(im.width)
                im = im.resize((int(round(im.width * sc)), int(round(im.height * sc))), Image.Resampling.LANCZOS)
            tiles.append((item, im))
            tot_h += hdr_h + im.height + pad

        sheet = Image.new("RGB", (max_w, tot_h), (24, 24, 27))
        d = ImageDraw.Draw(sheet)
        y = pad
        for item, im in tiles:
            iss = item["issues"]
            iss_str = ", ".join(f"{k}:{v}" for k, v in iss.items() if v) if isinstance(iss, dict) else str(iss)
            d.rectangle([pad, y, max_w - pad, y + hdr_h], fill=(127, 29, 29))
            d.text((pad + 12, y + 8), f"{item['unit_key']} / {item['window_file']}  [try={item['save_attempt']}]  {iss_str[:90]}", fill=(254, 242, 242), font=f_hdr)
            y += hdr_h
            sheet.paste(im, (pad, y))
            y += im.height + pad

        out_fp = task_dir / f"review_sheet_{si // per_sheet + 1:02d}.jpg"
        sheet.save(out_fp, format="JPEG", quality=92, subsampling=0)
        sheets.append({
            "sheet_path": str(out_fp),
            "windows": [
                {
                    "unit_key": it["unit_key"],
                    "window_file": it["window_file"],
                    "issues": it["issues"],
                    "review_rescue_granted": bool(it.get("review_rescue_granted")),
                    "level_c_fix_views": it.get("level_c_fix_views") or [],
                }
                for it in chunk
            ],
        })

    _rescue_cnt = sum(1 for it in flagged if it.get("review_rescue_granted"))
    return {
        "ok": True,
        "flagged_count": len(flagged),
        "rescue_budget_granted_count": _rescue_cnt,
        "sheets": sheets,
        "next_action": (
            f"共标记 {len(flagged)} 个残余告警窗口（其中 {_rescue_cnt} 个已开放 review-sheet 阶段 1 次定向补救保存额度）；"
            "请打开拼图与附带的 level_c_fix_views，对漏音(note_drop_or_double_accid)或拍数异常窗口集中补修 1 次并 save，随后进入 spanner-prepare。"
        ),
    }


def _delivery(run_dir, **opts):
    from app.step4_omr.agent_delivery import inspect_run
    return inspect_run(run_dir, _win_fname, **opts)


def cmd_status(run_dir: Path) -> dict[str, Any]:
    from app.step4_omr.agent_delivery import _load
    mp = _tasks_dir(run_dir) / "manifest.json"
    if not mp.is_file():
        raise FileNotFoundError(f"尚未运行 prepare，找不到 {mp}")
    doc = json.loads(mp.read_text(encoding="utf-8"))
    windows = doc.get("windows") or []
    by_page: dict[int, dict[str, Any]] = {}
    done_cnt = 0
    windows_needing_fix: list[dict[str, Any]] = []
    for w in windows:
        b = by_page.setdefault(w["page_no"], {"total": 0, "done": 0, "pending": 0, "pending_windows": []})
        b["total"] += 1
        out_p = _windows_dir(run_dir) / _win_fname(w["unit_key"], w["window_file"])
        saved_doc = _load(out_p)
        if (saved_doc.get("measures") and saved_doc.get("unit_key") == w["unit_key"]
                and saved_doc.get("window_file") == w["window_file"]
                and saved_doc.get("run_dir_name") in (None, "", run_dir.name)):
            b["done"] += 1
            done_cnt += 1
            if saved_doc.get("save_needs_fix"):
                windows_needing_fix.append({
                    "unit_key": w["unit_key"],
                    "window_file": w["window_file"],
                    "summary": saved_doc.get("save_issue_summary") or {},
                })
        else:
            b["pending"] += 1
            b["pending_windows"].append(f"{w['unit_key']}::{w['window_file']}")
    result = {
        "ok": True,
        "run_id": run_dir.name,
        "run_dir": str(run_dir),
        "profile": doc.get("profile") or "standard",
        "manifest_path": str(mp),
        "total_windows": len(windows),
        "done_windows": done_cnt,
        "pending_windows": len(windows) - done_cnt,
        "windows_needing_fix_count": len(windows_needing_fix),
        "windows_needing_fix": windows_needing_fix[:15],
        "ready_to_compile": (len(windows) > 0 and done_cnt == len(windows) and len(windows_needing_fix) == 0),
        "pages": [
            {
                "page_no": p,
                "total": by_page[p]["total"],
                "done": by_page[p]["done"],
                "pending": by_page[p]["pending"],
                "pending_sample": by_page[p]["pending_windows"][:5],
            }
            for p in sorted(by_page)
        ],
    }
    if doc.get("run_id"):
        result.update(_delivery(run_dir))
        if not result["ok"]:
            result["ready_to_compile"] = False
    return result


def _extract_octave_shift_event(d: dict[str, Any]) -> tuple[str, int, int | None] | None:
    """Parse both flat and nested octave_shift direction dicts -> (shift_type, size, explicit_staff)."""
    if not isinstance(d, dict):
        return None
    dt = str(d.get("type") or "").strip().lower()
    explicit_staff = int(d["staff"]) if d.get("staff") is not None else None
    if dt in ("octave_shift", "octave-shift"):
        st_v = str(d.get("shift_type") or d.get("val") or "").strip().lower()
        sz_v = int(d.get("size") or 8)
        if st_v in ("down", "up", "stop"):
            return (st_v, sz_v, explicit_staff)
        return None
    for nk in ("octave_shift", "octave-shift"):
        sub = d.get(nk)
        if isinstance(sub, dict):
            st_v = str(sub.get("type") or sub.get("shift_type") or sub.get("val") or "").strip().lower()
            sz_v = int(sub.get("size") or d.get("size") or 8)
            sub_st = int(sub["staff"]) if sub.get("staff") is not None else explicit_staff
            if st_v in ("down", "up", "stop"):
                return (st_v, sz_v, sub_st)
    return None


def _iter_measure_octave_shifts(mc: dict[str, Any]) -> list[tuple[int, str, int]]:
    """Return ordered list of (staff, shift_type, size) events inside one measure."""
    out: list[tuple[int, str, int]] = []
    for dk in ("header_directions", "directions"):
        for d in (mc.get(dk) or []):
            parsed = _extract_octave_shift_event(d)
            if parsed is not None:
                st_v, sz_v, exp_st = parsed
                out.append((exp_st if exp_st is not None else 1, st_v, sz_v))
    for v in (mc.get("voices") or []):
        if not isinstance(v, dict):
            continue
        d_staff = int(v.get("default_staff") or 1)
        for ev in (v.get("events") or []):
            if not isinstance(ev, dict):
                continue
            for edk in ("directions_before", "directions", "directions_after"):
                for d in (ev.get(edk) or []):
                    parsed = _extract_octave_shift_event(d)
                    if parsed is not None:
                        st_v, sz_v, exp_st = parsed
                        out.append((exp_st if exp_st is not None else d_staff, st_v, sz_v))
    return out



def _state_mentions_octave_shift(state_dict: dict[str, Any] | None, staff_num: int) -> bool:
    """Return True if an entry_state / exit_state explicitly declares an active 8va/8vb on staff_num."""
    if not isinstance(state_dict, dict) or not state_dict:
        return False
    for k in ("octave_shift", "octave_shifts", "active_octave_shift"):
        val = state_dict.get(k)
        if isinstance(val, dict):
            st_v = str(val.get("shift_type") or val.get("type") or "").strip().lower()
            st_n = val.get("staff")
            if st_v in ("down", "up", "8va", "8vb", "15ma", "15mb") and (st_n is None or int(st_n) == staff_num):
                return True
        elif isinstance(val, list):
            for item in val:
                if isinstance(item, dict):
                    st_v = str(item.get("shift_type") or item.get("type") or "").strip().lower()
                    st_n = item.get("staff")
                    if st_v in ("down", "up", "8va", "8vb", "15ma", "15mb") and (st_n is None or int(st_n) == staff_num):
                        return True
        elif isinstance(val, str):
            low = val.strip().lower()
            if low in ("down", "up", "8va", "8vb", "15ma", "15mb"):
                return True
    for flag_k in ("8va", "8vb", "15ma", "15mb"):
        if state_dict.get(flag_k):
            return True
    return False


def _inject_octave_shift_stop(
    prev_m: dict[str, Any] | None,
    next_m: dict[str, Any],
    *,
    staff: int,
    size: int,
) -> None:
    """Safely close a dangling octave_shift at the end of prev_m (or start of next_m as fallback)."""
    stop_dir = {"type": "octave_shift", "shift_type": "stop", "size": int(size or 8), "staff": int(staff)}
    if isinstance(prev_m, dict):
        voices = [v for v in (prev_m.get("voices") or []) if isinstance(v, dict)]
        target_v = next((v for v in voices if int(v.get("default_staff") or 1) == staff and (v.get("events") or [])), None)
        if target_v is not None:
            evs = target_v.get("events") or []
            last_ev = evs[-1]
            if isinstance(last_ev, dict):
                last_ev.setdefault("directions_after", []).append(stop_dir)
                return
    next_m.setdefault("header_directions", []).insert(0, stop_dir)


def _measure_first_octave_info(mc: dict[str, Any], staff_num: int) -> tuple[bool, str | None, int]:
    """Return (has_pitched_notes_on_staff, first_action_on_staff, pitched_notes_before_first_action)."""
    has_notes = False
    first_act: str | None = None
    notes_before_first = 0
    for dk in ("header_directions", "directions"):
        for d in (mc.get(dk) or []):
            if isinstance(d, dict) and str(d.get("type") or "").lower() in ("octave_shift", "octave-shift"):
                st = int(d.get("staff") or 1)
                tp = str(d.get("shift_type") or "").strip().lower()
                if st == staff_num and tp in ("down", "up", "stop") and first_act is None:
                    first_act = tp
    for v in (mc.get("voices") or []):
        if not isinstance(v, dict):
            continue
        def_st = int(v.get("default_staff") or (2 if int(v.get("voice") or 1) >= 5 else 1))
        for ev in (v.get("events") or []):
            if not isinstance(ev, dict):
                continue
            ev_st = int(ev.get("staff") or def_st)
            is_note_on_st = (str(ev.get("kind") or "note").lower() == "note" and ev_st == staff_num)
            if first_act is None:
                for dk in ("directions_before", "directions"):
                    for d in (ev.get(dk) or []):
                        if isinstance(d, dict) and str(d.get("type") or "").lower() in ("octave_shift", "octave-shift"):
                            st = int(d.get("staff") or ev_st)
                            tp = str(d.get("shift_type") or "").strip().lower()
                            if st == staff_num and tp in ("down", "up", "stop") and first_act is None:
                                first_act = tp
            if is_note_on_st:
                has_notes = True
                if first_act is None:
                    notes_before_first += 1
            if first_act is None:
                for d in (ev.get("directions_after") or []):
                    if isinstance(d, dict) and str(d.get("type") or "").lower() in ("octave_shift", "octave-shift"):
                        st = int(d.get("staff") or ev_st)
                        tp = str(d.get("shift_type") or "").strip().lower()
                        if st == staff_num and tp in ("down", "up", "stop") and first_act is None:
                            first_act = tp
    return has_notes, first_act, notes_before_first


def _guard_cross_window_octave_shifts(
    stitched_units: list[dict[str, Any]],
    win_meta_by_unit_gm: dict[tuple[str, int], tuple[str, dict[str, Any], dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Auto-close unclosed 8va/8vb across window/system boundaries, before full-rest measures,
    or whenever a subsequent bar starts a mid-bar brand-new octave_shift after non-8va notes."""
    auto_closed: list[dict[str, Any]] = []
    by_part: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    for u in stitched_units:
        tids = tuple(str(t) for t in (u.get("track_ids") or [u.get("unit_key") or ""]))
        by_part.setdefault(tids, []).append(u)

    for _, part_units in by_part.items():
        active_oct: dict[int, tuple[int, str, int]] = {}
        prev_win_sig: tuple[str, str] | None = None
        prev_m: dict[str, Any] | None = None
        prev_exit_state: dict[str, Any] = {}
        for u in part_units:
            uk = str(u.get("unit_key") or "")
            for mc in (u.get("measures") or []):
                if not isinstance(mc, dict):
                    continue
                gm = int(mc.get("global_m") or 0)
                w_file, entry_st, exit_st = win_meta_by_unit_gm.get((uk, gm), ("", {}, {}))
                cur_win_sig = (uk, w_file)
                m_octs = _iter_measure_octave_shifts(mc)

                if active_oct:
                    for st_num, (open_gm, stype, sz) in list(active_oct.items()):
                        has_notes, first_act, notes_before = _measure_first_octave_info(mc, st_num)
                        close_reason = ""
                        # Rule 1: An 8va/8vb bracket NEVER remains open into a whole-measure rest (0 pitched notes)
                        if not has_notes and first_act != "stop":
                            close_reason = "unclosed_octave_shift_before_rest_measure"
                        # Rule 2: A brand-new down/up starting mid-bar (after >=1 non-8va notes) or switching direction
                        # proves the earlier octave_shift already ended (bar-start courtesy restatement is preserved!)
                        elif first_act in ("down", "up") and (notes_before >= 1 or first_act != stype):
                            close_reason = "unclosed_octave_shift_before_new_octave_start"
                        # Rule 3: Cross-window boundary without continuation in entry_state or prev_exit_state
                        elif (
                            prev_win_sig is not None
                            and cur_win_sig != prev_win_sig
                            and first_act is None
                            and not _state_mentions_octave_shift(entry_st, st_num)
                            and not _state_mentions_octave_shift(prev_exit_state, st_num)
                        ):
                            close_reason = "unclosed_octave_shift_across_window_boundary"

                        if close_reason:
                            _inject_octave_shift_stop(prev_m, mc, staff=st_num, size=sz)
                            del active_oct[st_num]
                            auto_closed.append({
                                "unit_key": uk,
                                "opened_at_m": open_gm,
                                "closed_before_m": gm,
                                "staff": st_num,
                                "shift_type": stype,
                                "size": sz,
                                "reason": close_reason,
                            })

                for s, t, sz in m_octs:
                    if t in ("down", "up"):
                        active_oct[s] = (gm, t, sz)
                    elif t == "stop":
                        if s in active_oct:
                            del active_oct[s]
                        else:
                            active_oct.clear()

                prev_win_sig = cur_win_sig
                prev_m = mc
                prev_exit_state = exit_st
    return auto_closed


def cmd_save(
    run_dir: Path,
    unit_key: str,
    window_file: str,
    json_file_or_str: str,
    *,
    agent_label: str = "desktop-agent-high",
) -> dict[str, Any]:
    win_out_dir = _windows_dir(run_dir)
    p = Path(json_file_or_str)
    raw_text = p.read_text(encoding="utf-8") if p.is_file() else json_file_or_str
    parsed = extract_json_object(raw_text)
    measures = parsed.get("measures")
    if not isinstance(measures, list) or not measures:
        raise ValueError("JSON 必须包含非空的 'measures' 列表")

    _, _, jobs = load_step4_jobs(run_dir, unit_keys={unit_key})
    if not jobs:
        raise FileNotFoundError(f"在 {run_dir.name} 中未找到单元 {unit_key}")
    job = jobs[0]
    s4a = _load_s4a(run_dir)
    u4a = next((u for u in s4a.get("units") or [] if u.get("unit_key") == unit_key), None)
    if not u4a:
        raise FileNotFoundError(f"step4a_copista.json 中缺少单元 {unit_key}")
    win_meta = next((w for w in (u4a.get("reading_windows") or []) if w.get("window_file") == window_file), None)
    if not win_meta:
        raise FileNotFoundError(f"单元 {unit_key} 中未找到窗口 {window_file}")

    ov_by_gm = {
        int(mw["global_m"]): bool(mw.get("is_overlap_left") or mw.get("is_overlap_right"))
        for mw in (win_meta.get("measures_in_window") or [])
    }
    fallback_ts = next((str(t["value"]) for t in job.time_signatures_prior if t.get("value")), "4/4")

    expected_gms = [
        int(mw["global_m"])
        for mw in (win_meta.get("measures_in_window") or [])
        if mw.get("global_m") is not None
    ]
    expected_gm_set = set(expected_gms)
    bar_in_sys_by_gm = {
        int(mw["global_m"]): int(mw.get("bar_in_system") or 0)
        for mw in (win_meta.get("measures_in_window") or [])
        if mw.get("global_m") is not None
    }
    prior_ts_by_bar = {
        int(t.get("bar_in_system") or 0): str(t.get("value") or "").strip()
        for t in (job.time_signatures_prior or [])
        if t.get("value")
    }
    prior_ts_values = set(prior_ts_by_bar.values())
    try:
        submitted = [int(m.get("global_m") or 0) for m in measures if isinstance(m,dict)]
    except (TypeError, ValueError):
        submitted = []
    if (len(submitted)!=len(measures) or len(set(submitted))!=len(submitted)
            or (expected_gms and sorted(submitted)!=sorted(expected_gms))):
        return dict(ok=False, rejected_wrong_measure=True, needs_fix=True, error="MEASURE_COVERAGE",
                    expected_measures=expected_gms, submitted_measures=submitted, stop_retrying=False,
                    next_action="Existing save preserved. Supply one record per expected bar in order. For merged boxes repair Step 3 first.")
    if submitted != sorted(submitted):
        return dict(ok=False, needs_fix=True, error="MEASURE_ORDER", expected_measures=expected_gms)
    density_by_gm = {
        int(m.get("global_m") or 0): (m.get("density") or {})
        for m in (u4a.get("measures") or [])
        if m.get("global_m") is not None
    }
    _VALID_NOTE_TYPES = {"maxima", "long", "breve", "whole", "half", "quarter", "eighth", "16th", "32nd", "64th", "128th"}
    _TYPE_TYPO_HINTS = {
        "sixteenth": "16th", "thirty-second": "32nd", "thirtysecond": "32nd",
        "sixty-fourth": "64th", "eighth_note": "eighth", "quarter_note": "quarter",
        "half_note": "half", "whole_note": "whole", "8th": "eighth", "4th": "quarter",
    }
    _PITCH_RE = re.compile(r"^[A-G](?:#|##|b|bb)?[0-8]$")

    # Detect active profile from manifest.json so strong-model ('standard') runs pay ZERO extra token/review overhead
    active_profile = "standard"
    _mp_doc: dict[str, Any] = {}
    mp_path = _tasks_dir(run_dir) / "manifest.json"
    if mp_path.is_file():
        try:
            _mp_doc = json.loads(mp_path.read_text(encoding="utf-8"))
            active_profile = str(_mp_doc.get("profile") or "standard").strip().lower()
        except Exception:
            active_profile = "standard"
            _mp_doc = {}
    is_precision_profile = active_profile in ("precision", "workbuddy")
    is_vocal = bool(is_vocal_job(job))
    stype_low = str(job.staff_type or "5-line").strip().lower()
    locked_meter_map: dict[int, str] = {}
    if active_profile == "workbuddy":
        _mm_p = _tasks_dir(run_dir) / "meter_map.json"
        if _mm_p.is_file():
            try:
                _mm_raw = json.loads(_mm_p.read_text(encoding="utf-8"))
                if isinstance(_mm_raw, dict):
                    for _k, _v in _mm_raw.items():
                        _ks = re.sub(r"^[Mm]", "", str(_k).strip())
                        if _ks.isdigit() and str(_v or "").strip():
                            locked_meter_map[int(_ks)] = str(_v).strip()
            except Exception:
                locked_meter_map = {}
        if not locked_meter_map and (_mp_doc.get("meter_strips") or _mp_doc.get("meter_candidates")):
            return {
                "ok": False,
                "error": "METER_LOCK_REQUIRED",
                "unit_key": unit_key,
                "window_file": window_file,
                "needs_fix": True,
                "stop_retrying": False,
                "next_action": (
                    "尚未锁定全页拍号（找不到 meter_map.json）！请先完成第 2 步：核对 meter_strips 与 manifest.json 的 meter_candidates，"
                    "写入 _tmp_meters.json 并运行 1 次 `set-meters` 刷新各窗骨架与连音算术提示后，再重新打开 prompt.txt 并 save！"
                ),
            }

    out_ms = []
    seen_gms: set[int] = set()
    issues = []
    band_issues = []
    schema_issues = []
    missing_staff_issues = []
    lazy_rest_issues = []
    meter_issues = []
    meter_change_checks = []
    mark_omission_alerts = []
    pending_midbar_clef_restores: list[tuple[list[dict[str, Any]], int, str, str]] = []
    pending_lh_staff_restores: list[dict[str, Any]] = []
    pending_bogus_8vb_strips: list[tuple[dict[str, Any], int]] = []
    _det_below_oct_gms: set[int] | None = None
    octave_shift_checks = []
    unclosed_octave_shifts: list[dict[str, Any]] = []
    win_open_oct: dict[int, tuple[int, str, int]] = {}
    tremolo_checks = []
    specialist_requests_by_gm: dict[int, list[dict[str, Any]]] = {}
    _CLEF_MIDLINE_DIAT = {"G2": 34, "F4": 22, "C3": 28, "C4": 26, "G2-8VB": 27, "G2+8VA": 41, "F4-8VB": 15}
    _STEP_DIAT_IDX = {"C": 0, "D": 1, "E": 2, "F": 3, "G": 4, "A": 5, "B": 6}

    def _diat_pos_in_clef(p_str: str, clef_code: str) -> int | None:
        m_dp = re.fullmatch(r"([A-G])(?:#|##|b|bb)?(-?\d+)", str(p_str or "").strip())
        if not m_dp:
            return None
        mid = _CLEF_MIDLINE_DIAT.get(str(clef_code or "G2").strip().upper())
        if mid is None:
            return None
        return (int(m_dp.group(2)) * 7 + _STEP_DIAT_IDX[m_dp.group(1)]) - mid

    active_clef_scan: dict[int, str] = {}
    for _sm_c in (u4a.get("staves_matched") or []):
        if isinstance(_sm_c, dict):
            _si_c = int(_sm_c.get("staff_local_idx") or 1)
            active_clef_scan[_si_c] = str(_sm_c.get("effective_clef") or _sm_c.get("detected_clef") or _sm_c.get("prior_clef") or ("F4" if _si_c == 2 else "G2"))
    for _es_c in (parsed.get("entry_state") or {}).get("staves") or []:
        if isinstance(_es_c, dict) and _es_c.get("clef"):
            active_clef_scan[int(_es_c.get("staff") or 1)] = str(_es_c["clef"])
    entry_state_dict = parsed.get("entry_state") if isinstance(parsed.get("entry_state"), dict) else {}
    exit_state_dict = parsed.get("exit_state") if isinstance(parsed.get("exit_state"), dict) else {}
    start_bar = bar_in_sys_by_gm.get(min(expected_gms, default=0), 0)
    prior_bars = [n for n in prior_ts_by_bar if n <= start_bar]
    active_ts_scan = str(entry_state_dict.get("time_sig") or
                         (prior_ts_by_bar[max(prior_bars)] if prior_bars else "")).strip()
    focus_staff_win: int | None = int(win_meta["focus_staff"]) if win_meta.get("focus_staff") is not None else None
    all_staff_anchors_by_gm = {
        int(m.get("global_m") or 0): list(m.get("anchors") or [])
        for m in (u4a.get("measures") or [])
        if m.get("global_m") is not None
    }
    anchors_by_gm = {
        gm_k: ([a for a in ancs_k if int(a.get("staff") or 1) == focus_staff_win] if focus_staff_win is not None else list(ancs_k))
        for gm_k, ancs_k in all_staff_anchors_by_gm.items()
    }
    prev_tuplet_scan: tuple[int, int] | None = None
    prev_beamed_tremolo_scan: int = 0
    if active_profile == "workbuddy":
        _rt_in = entry_state_dict.get("recent_tuplet")
        if isinstance(_rt_in, dict) and int(_rt_in.get("actual") or 0) >= 2 and int(_rt_in.get("normal") or 0) >= 1:
            prev_tuplet_scan = (int(_rt_in["actual"]), int(_rt_in["normal"]))
        _rbt_in = entry_state_dict.get("recent_beamed_tremolo")
        if isinstance(_rbt_in, int) and _rbt_in >= 1:
            prev_beamed_tremolo_scan = _rbt_in
        if prev_tuplet_scan is None or prev_beamed_tremolo_scan == 0:
            _rw_list = list(u4a.get("reading_windows") or [])
            _w_idx = next((i for i, rw in enumerate(_rw_list) if rw.get("window_file") == window_file), -1)
            if _w_idx > 0:
                _prev_wf = str(_rw_list[_w_idx - 1].get("window_file") or "")
                _prev_p = win_out_dir / _win_fname(unit_key, _prev_wf)
                if _prev_p.is_file():
                    try:
                        _pdoc = json.loads(_prev_p.read_text(encoding="utf-8"))
                        _pex = _pdoc.get("exit_state") if isinstance(_pdoc.get("exit_state"), dict) else {}
                        if prev_tuplet_scan is None:
                            _prt = _pex.get("recent_tuplet")
                            if isinstance(_prt, dict) and int(_prt.get("actual") or 0) >= 2 and int(_prt.get("normal") or 0) >= 1:
                                prev_tuplet_scan = (int(_prt["actual"]), int(_prt["normal"]))
                            elif isinstance(_pdoc.get("measures"), list) and _pdoc["measures"]:
                                prev_tuplet_scan = _extract_last_tuplet_from_measure(_pdoc["measures"][-1])
                        if prev_beamed_tremolo_scan == 0:
                            _prbt = _pex.get("recent_beamed_tremolo")
                            if isinstance(_prbt, int) and _prbt >= 1:
                                prev_beamed_tremolo_scan = _prbt
                            elif isinstance(_pdoc.get("measures"), list) and _pdoc["measures"]:
                                prev_beamed_tremolo_scan = _extract_beamed_tremolo_from_measure(_pdoc["measures"][-1])
                    except Exception:
                        pass
    _BAND_ISSUE_CODES = {
        "invalid_tab_position",
        "tab_pitch_mismatch",
        "tab_pair_pitch_mismatch",
        "tab_5line_cross_mismatch",
        "invalid_drum_piece",
        "invalid_chord_symbol",
    }
    part_hint = str(job.canonical_instrument or job.label_zh or "")
    is_drum_kit = (str(job.staff_type or "").strip().lower() == "drum-kit")
    for m_obj in measures:
        if not isinstance(m_obj, dict):
            continue
        gm = int(m_obj.get("global_m") or 0)
        seen_gms.add(gm)
        mc = dict(m_obj)
        mc["_is_overlap"] = ov_by_gm.get(gm, False)
        out_ms.append(mc)
        _locked_ts_m = locked_meter_map.get(gm)
        _is_locked_unmeasured = str(_locked_ts_m or "").strip().lower() == "unmeasured"
        if _is_locked_unmeasured:
            mc["unmeasured"] = True
            if str(mc.get("time_sig") or "").strip().lower() in ("unmeasured", "free", "cadenza"):
                mc.pop("time_sig", None)
        elif active_profile == "workbuddy" and bool(mc.get("unmeasured")):
            # Anti-abuse guard: allow unmeasured:true without set-meters lock ONLY when Step 4a raw
            # duration genuinely deviates far from the locked meter (true cadenza overflow or tail).
            from app.step4_omr.copista_draft import _copista_cross_hand_quarter_sum

            _p_lk = _parse_meter_fraction(_locked_ts_m or active_ts_scan or fallback_ts)
            _lk_q = float(_p_lk[2]) if _p_lk else 4.0
            _cq_u, _svq_u, _nn_u = _copista_cross_hand_quarter_sum(anchors_by_gm.get(gm) or [])
            _legit_unm = (
                (_cq_u >= _lk_q * 1.35 and _nn_u >= 36)
                or (_svq_u <= _lk_q * 0.55 and _cq_u <= _lk_q * 0.65 and _nn_u >= 4)
            )
            if not _legit_unm:
                mc["unmeasured"] = False
                meter_issues.append({
                    "global_m": gm,
                    "expected_ts": _locked_ts_m or active_ts_scan or fallback_ts,
                    "written_ts": "unmeasured",
                    "message": (
                        f"M{gm}: 底稿时值约 {_cq_u:g} 拍（单声部 {_svq_u:g} 拍、{_nn_u} 音），符合常规拍号 {_locked_ts_m or active_ts_scan or fallback_ts}，"
                        "严禁滥用 unmeasured:true 逃避拍数校验！请按锁定拍号核对真实节奏。"
                    ),
                })

        eff_fallback_ts = (None if _is_locked_unmeasured else _locked_ts_m) or active_ts_scan or fallback_ts
        err = _measure_beat_error(mc, eff_fallback_ts)
        # Multi-voice unmeasured sync guard: even on a genuine unmeasured bar, simultaneous voices
        # (e.g. RH + LH playing together) must stay reasonably balanced in total duration!
        if active_profile == "workbuddy" and mc.get("unmeasured") and err <= 0.05:
            _unm_v_qs: list[tuple[int, float]] = []
            for _vu in (mc.get("voices") or []):
                if not isinstance(_vu, dict):
                    continue
                _evu = [e for e in (_vu.get("events") or []) if isinstance(e, dict) and str(e.get("kind") or "").lower() != "measure_rest"]
                if not _evu:
                    continue
                _q_vu = sum(
                    _POLY_DUR_Q.get(str(e.get("type") or "quarter").strip().lower(), 0.25)
                    * (1.5 if int(e.get("dots") or 0) == 1 else (1.75 if int(e.get("dots") or 0) == 2 else 1.0))
                    * (float((e.get("tuplet") or {}).get("normal") or 1) / max(1.0, float((e.get("tuplet") or {}).get("actual") or 1)) if isinstance(e.get("tuplet"), dict) else 1.0)
                    for e in _evu
                    if not e.get("chord") and not e.get("grace")
                )
                if _q_vu > 0.0:
                    _unm_v_qs.append((int(_vu.get("voice") or 1), _q_vu))
            if len(_unm_v_qs) >= 2:
                _max_vq = max(q for _, q in _unm_v_qs)
                _min_vq = min(q for _, q in _unm_v_qs)
                if (_max_vq - _min_vq) > 1.5:
                    issues.append({
                        "global_m": gm,
                        "beat_err_q": round(_max_vq - _min_vq, 3),
                        "unmeasured_voice_imbalance": (
                            f"M{gm} 虽然标为 unmeasured，但同时发声的多个 voice 总时长严重失衡"
                            f"（{', '.join(f'v{vid}={q:.2f}q' for vid, q in _unm_v_qs)}，相差 {_max_vq - _min_vq:.2f} 拍）；"
                            "请核对各声部 16分/32分符杠或确认是否为常规拍号小节！"
                        ),
                    })
        if err > 0.05:
            _bi_rec: dict[str, Any] = {"global_m": gm, "beat_err_q": round(err, 3)}
            if active_profile == "workbuddy" and not job.is_unpitched and stype_low != "tab" and not job.is_tab_pair:
                _ts_cur_hint = str(mc.get("time_sig") or eff_fallback_ts or "").strip()
                if err > 1.5 and not mc.get("unmeasured"):
                    from app.step4_omr.copista_draft import _copista_cross_hand_quarter_sum

                    _p_ch = _parse_meter_fraction(_ts_cur_hint)
                    _ch_q = float(_p_ch[2]) if _p_ch else 4.0
                    _bar_a_ch = anchors_by_gm.get(gm) or []
                    _has_r_ch = any(str(a.get("kind") or "note") == "rest" for a in _bar_a_ch)
                    _cq_ch, _svq_ch, _nn_ch = _copista_cross_hand_quarter_sum(_bar_a_ch)
                    _non_ch_n = sum(1 for a in _bar_a_ch if str(a.get("kind") or "note") == "note" and not a.get("chord") and not a.get("grace"))
                    if (not _has_r_ch) and _non_ch_n >= 48 and (_non_ch_n * 0.125) >= _ch_q * 1.35 and (
                        (len(u4a.get("measures") or []) == 1 and _cq_ch >= _ch_q * 1.45)
                        or _svq_ch >= _ch_q * 1.65
                    ):
                        _bi_rec["cadenza_hint"] = (
                            f"M{gm} 无休止且含 {_nn_ch} 音（{_non_ch_n} 起音、底稿~{_cq_ch:g} 拍），远超 {_ts_cur_hint}；"
                            f"若原图为无小节线自由华彩段，请在 M{gm} 设为 \"unmeasured\":true 并保留全部真实音符（严禁删音凑拍）！"
                        )
                _d4a_h = density_by_gm.get(gm) or {}
                _has_dt_h = int(_d4a_h.get("det_tuplet_count") or 0) >= 1 or bool(_d4a_h.get("det_tuplet_types"))
                _det_tt_h = [int(x) for x in (_d4a_h.get("det_tuplet_types") or []) if str(x).isdigit()]
                _cop_atks_h = _collapse_anchors_to_attacks(anchors_by_gm.get(gm) or [])
                _tup_clues_h: list[str] = []
                for _vh in (mc.get("voices") or []):
                    if not isinstance(_vh, dict):
                        continue
                    _evs_h = list(_vh.get("events") or [])
                    _atks_h = _collapse_events_to_attacks(_evs_h, _cop_atks_h)
                    _cands_h = _solve_safe_implicit_tuplet_candidates(
                        _atks_h,
                        _ts_cur_hint,
                        prev_tuplet=prev_tuplet_scan,
                        has_det_tuplet=_has_dt_h,
                        det_tuplet_types=_det_tt_h,
                        allow_tremolo_promote=True,
                    )
                    if _cands_h:
                        _tup_clues_h.append(
                            f"v{int(_vh.get('voice') or 1)}: " + "；或".join(_format_tuplet_candidate_zh(_c, _ts_cur_hint) for _c in _cands_h[:2])
                        )
                if _tup_clues_h:
                    _bi_rec["tuplet_hint"] = " | ".join(_tup_clues_h[:2])
            issues.append(_bi_rec)

        # Anti-hallucinated time signature guard (catches invented meters like 6/4 or 5/4 used to absorb miscounted notes)
        raw_ts = str(mc.get("time_sig") or "").strip()
        bar_in_sys = int(mc.get("bar_in_system") or bar_in_sys_by_gm.get(gm) or 0)
        if mc.get("unmeasured") and raw_ts.lower() in ("unmeasured", "free", "cadenza"):
            mc.pop("time_sig", None)
            raw_ts = ""
        if raw_ts and not mc.get("unmeasured"):
            norm_raw = "4/4" if raw_ts.upper() == "C" else ("2/2" if raw_ts.upper() in ("C|", "CUT") else raw_ts)
            norm_prev = "4/4" if active_ts_scan.upper() == "C" else ("2/2" if active_ts_scan.upper() in ("C|", "CUT") else active_ts_scan)
            from app.step4_omr.schema import parse_time_sig
            ts_valid = bool(parse_time_sig(norm_raw))
            if not ts_valid:
                schema_issues.append({
                    "global_m": gm,
                    "event_idx": 0,
                    "message": f"非法拍号 time_sig={raw_ts!r}，必须形如 '4/4'、'3/4'、'6/8'",
                })
            else:
                expected_prior_here = (None if _is_locked_unmeasured else _locked_ts_m) or prior_ts_by_bar.get(bar_in_sys)
                expected_prior_here = {"C":"4/4", "CUT":"2/2", "C|":"2/2"}.get(str(expected_prior_here).upper(), expected_prior_here)
                if expected_prior_here and norm_raw != expected_prior_here:
                    _src_lbl = "跨声部锁定拍号" if _locked_ts_m else "Step 2/4a 先验拍号"
                    meter_issues.append({
                        "global_m": gm,
                        "expected_ts": expected_prior_here,
                        "written_ts": raw_ts,
                        "message": (
                            f"M{gm}: time_sig={raw_ts!r} 与{_src_lbl} {expected_prior_here!r} 冲突；"
                            "严禁虚构拍号（如 5/4、6/4）来凑时值，请对照原图确认真实拍号并重新数拍！"
                        ),
                    })
                elif not _locked_ts_m and norm_prev and norm_raw != norm_prev and norm_raw not in prior_ts_values:
                    msg_mc = (
                        f"M{gm}: time_sig changed '{norm_prev}' -> '{raw_ts}' (not in time_signatures_prior). "
                        f"Verify on zoom_clean_path that '{raw_ts}' is actually engraved at M{gm}; "
                        f"NEVER invent a fake time signature (e.g. 5/4 or 6/4) to absorb miscounted subdivisions — recount in '{norm_prev}' if unprinted!"
                    )
                    meter_change_checks.append(msg_mc)
                    if err > 0.05:
                        meter_issues.append({
                            "global_m": gm,
                            "expected_ts": norm_prev,
                            "written_ts": raw_ts,
                            "message": msg_mc,
                        })
                active_ts_scan = norm_raw

        vrep = verify_measure(
            mc,
            active_ts_str=(None if _is_locked_unmeasured else _locked_ts_m) or active_ts_scan or fallback_ts,
            n_staves=job.n_staves,
            is_unpitched=job.is_unpitched,
            barline_trust="high",
            unit_trust="high",
            is_drum_kit=is_drum_kit,
            is_tab_pair=job.is_tab_pair,
            tab_lines=job.tab_lines,
            part_name=part_hint,
            strict_tab_octave=(active_profile == "workbuddy"),
        )
        for bi in (vrep.get("issues") or []):
            if not isinstance(bi, dict):
                continue
            if bi.get("code") in _BAND_ISSUE_CODES:
                band_issues.append({
                    "global_m": gm,
                    "code": bi.get("code"),
                    "message": bi.get("message") or "",
                })
            elif bi.get("code") == "unpaired_tremolo":
                schema_issues.append({
                    "global_m": gm,
                    "event_idx": int(bi.get("event_idx") or 0) + 1,
                    "message": bi.get("message") or "双音震音 tremolo_type='start'/'stop' 未成对闭合",
                })

        if active_profile == "workbuddy" and job.n_staves >= 2 and not job.is_tab_pair and not is_drum_kit and not mc.get("unmeasured"):
            vbs = [vb for vb in (vrep.get("voice_beats") or []) if isinstance(vb, dict) and not vb.get("exact")]
            s1_errs = [
                (int(vb.get("voice") or 1), float(vb.get("actual_float") or 0.0) - float(vb.get("expected_float") or 0.0))
                for vb in vbs if int(vb.get("default_staff") or 1) == 1
            ]
            s2_errs = [
                (int(vb.get("voice") or 5), float(vb.get("actual_float") or 0.0) - float(vb.get("expected_float") or 0.0))
                for vb in vbs if int(vb.get("default_staff") or 1) >= 2
            ]
            for v1_id, d1 in s1_errs:
                for v2_id, d2 in s2_errs:
                    if abs(d1) >= 0.12 and abs(d2) >= 0.12 and (d1 * d2) < 0 and abs(d1 + d2) <= 0.08:
                        src_v, dst_v, dst_st = (v1_id, v2_id, 1) if d1 > 0 else (v2_id, v1_id, 2)
                        issues.append({
                            "global_m": gm,
                            "code": "cross_staff_voice_mismatch",
                            "message": (
                                f"M{gm} 疑似跨谱表声部归属错位：v{v1_id} 偏差 {d1:+.2g} 拍、v{v2_id} 偏差 {d2:+.2g} 拍（两者恰好互补抵消）！"
                                f"请检查符杠是否跨越上下谱表，把多出的 {abs(d1):g} 拍跨谱表音符从 v{src_v} 移入 v{dst_v}（并保持 \"staff\":{dst_st}），不要按颜色拆成两条声部。"
                            ),
                        })

        # Safety guard 1: Schema typos (type/pitch) & dual-staff coverage & anti-lazy-rest check
        staves_covered: set[int] = set()
        staff_has_non_rest: dict[int, bool] = {}
        total_notes_in_bar = 0
        for v in (mc.get("voices") or []):
            if not isinstance(v, dict):
                continue
            def_st = int(v.get("default_staff") or 1)
            for ei, ev in enumerate(v.get("events") or []):
                if not isinstance(ev, dict):
                    continue
                ev_st = int(ev.get("staff") or def_st)
                staves_covered.add(ev_st)
                k = str(ev.get("kind") or "note").strip().lower()
                if k == "measure_rest":
                    continue
                t_raw = str(ev.get("type") or "").strip()
                t_low = t_raw.lower()
                if t_low and t_low not in _VALID_NOTE_TYPES:
                    hint = _TYPE_TYPO_HINTS.get(t_low)
                    msg = f"非法时值 type={t_raw!r}" + (f"，应改为 {hint!r}" if hint else "")
                    schema_issues.append({"global_m": gm, "event_idx": ei + 1, "message": msg})
                if k == "note":
                    total_notes_in_bar += 1
                    staff_has_non_rest[ev_st] = True
                    p_raw = ev.get("pitch")
                    if p_raw is not None and str(p_raw).strip() and not _PITCH_RE.match(str(p_raw).strip()):
                        schema_issues.append({
                            "global_m": gm,
                            "event_idx": ei + 1,
                            "message": f"非法音高格式 pitch={p_raw!r}，必须形如 'C4'/'F#5'/'Bb3'",
                        })

        # Safety guard 2: Dual-staff (e.g. 5-line+TAB or Piano) must cover both staves (or focus_staff in fine-grained mode)
        if job.n_staves >= 2 and not mc.get("measure_repeat") and not mc.get("multiple_rest"):
            req_staves = [focus_staff_win] if focus_staff_win is not None else list(range(1, job.n_staves + 1))
            missing_st = [s for s in req_staves if s not in staves_covered]
            if missing_st:
                missing_staff_issues.append({
                    "global_m": gm,
                    "missing_staves": missing_st,
                    "message": (
                        f"本窗为精细聚焦 S{focus_staff_win}，M{gm} 缺少 staff {missing_st}"
                        if focus_staff_win is not None
                        else f"本单元为 {job.n_staves} 行谱，M{gm} 缺少 staff {missing_st}（双行谱须同时写 voice 1 与 voice 5）"
                    ),
                })
            elif focus_staff_win is None and job.is_tab_pair and (staff_has_non_rest.get(1) != staff_has_non_rest.get(2)):
                missing_staff_issues.append({
                    "global_m": gm,
                    "missing_staves": [2 if staff_has_non_rest.get(1) else 1],
                    "message": f"五线+TAB 双行 M{gm} 只有一行有音符、另一行全空，请核对原图补齐双行",
                })

        # Safety guard 3: Anti-lazy-rest — block writing measure_rest on bars with clear engraved notes/ink
        if total_notes_in_bar == 0 and not mc.get("measure_repeat") and not mc.get("multiple_rest"):
            d4a = density_by_gm.get(gm) or {}
            if (
                d4a
                and d4a.get("is_empty_or_rest_est") is False
                and (int(d4a.get("note_count") or 0) >= 2 or float(d4a.get("ink_ratio_staff") or 0.0) >= 0.30)
            ):
                lazy_rest_issues.append({
                    "global_m": gm,
                    "note_count_4a": int(d4a.get("note_count") or 0),
                    "ink_ratio_staff": round(float(d4a.get("ink_ratio_staff") or 0.0), 3),
                    "message": f"M{gm} 原图有明显音符墨迹，疑似偷懒填了整小节休止；请重看 zoom_clean_path 确认",
                })
        # Safety guard 3b: Anti-phantom-whole-note — catch mistaking a hanging whole-measure rest rectangle for B4/whole
        elif (
            1 <= total_notes_in_bar <= 2
            and not job.is_unpitched
            and not job.is_tab_pair
            and stype_low != "tab"
            and not mc.get("measure_repeat")
            and not mc.get("multiple_rest")
        ):
            d4a = density_by_gm.get(gm) or {}
            if d4a and int(d4a.get("note_count") or 0) == 0 and int(d4a.get("det_mrest_count") or 0) >= 1:
                note_evs_bar = [
                    ev
                    for v in (mc.get("voices") or []) if isinstance(v, dict)
                    for ev in (v.get("events") or [])
                    if isinstance(ev, dict) and str(ev.get("kind") or "note").strip().lower() == "note"
                ]
                if note_evs_bar and all(
                    str(ev.get("type") or "").strip().lower() in ("whole", "half")
                    and not ev.get("accidental")
                    and not ev.get("grace")
                    and not ev.get("tuplet")
                    and not ev.get("lyrics")
                    for ev in note_evs_bar
                ):
                    lazy_rest_issues.append({
                        "global_m": gm,
                        "note_count_4a": 0,
                        "det_mrest_count": int(d4a.get("det_mrest_count") or 0),
                        "message": (
                            f"M{gm}: Copista 检出 0 个音符且检出整小节休止符(mRest)，但你写了全音符/二分音符；"
                            "请核对原图上第四线下的黑方块是否为整小节休止符(measure_rest)，切勿误写成 B4/C5 全音符！"
                        ),
                    })

        # Universal lightweight octave_shift polarity & open/close tracking (fires ONLY if octave_shift is emitted)
        _bar_dirs_all: list[dict[str, Any]] = [
            d for dk in ("header_directions", "directions")
            for d in (mc.get(dk) or []) if isinstance(d, dict)
        ]
        for v in (mc.get("voices") or []):
            if not isinstance(v, dict):
                continue
            for ev in (v.get("events") or []):
                if not isinstance(ev, dict):
                    continue
                for edk in ("directions_before", "directions_after", "directions"):
                    for d in (ev.get(edk) or []):
                        if isinstance(d, dict):
                            _bar_dirs_all.append(d)
        for st_oct, st_v, sz_v in _iter_measure_octave_shifts(mc):
            if st_v == "up":
                win_open_oct[st_oct] = (gm, st_v, sz_v)
                octave_shift_checks.append(
                    f"M{gm}: octave_shift has shift_type='up' (which means 8vb / 1 octave LOWER!). If the score prints 8va (1 octave HIGHER), change it to 'down' and re-save."
                )
                # Guard against hallucinated 8vb/15mb (e.g. misreading '2 Ped.' under piano LH treble clef as '2 8va = 15mb'):
                # On-demand corridor check (runs ONLY when shift_type='up' is actually written, zero cost on normal bars).
                if _det_below_oct_gms is None:
                    _det_below_oct_gms = set()
                    try:
                        from app.step4_omr.copista_draft import detect_corridor_octave_lines_for_job
                        _raw_octs_chk = detect_corridor_octave_lines_for_job(job, u4a)
                        _mboxes_chk = list(job.measure_boxes or [])
                        _ox_chk = float(job.clean_bbox_px[0]) if job.clean_bbox_px else 0.0
                        for _oc_chk in (_raw_octs_chk or []):
                            if str(_oc_chk.get("side") or "").lower() == "below" or str(_oc_chk.get("shift_type") or "").lower() == "up":
                                _x0_c = float(_oc_chk.get("x0") or 0.0)
                                _x1_c = float(_oc_chk.get("x1") or _x0_c)
                                for _bi_c, _mb_c in enumerate(_mboxes_chk):
                                    _mx0 = float(_mb_c[0]) - _ox_chk
                                    _mx1 = float(_mb_c[2]) - _ox_chk
                                    if _x1_c >= _mx0 and _x0_c <= _mx1:
                                        _det_below_oct_gms.add(int(job.global_m_start) + _bi_c)
                    except Exception:
                        pass
                _diat_idx_8vb = {"C": 0, "D": 1, "E": 2, "F": 3, "G": 4, "A": 5, "B": 6}
                _st_written_diats: list[int] = []
                for _vo_u in (mc.get("voices") or []):
                    if not isinstance(_vo_u, dict):
                        continue
                    _def_u = int(_vo_u.get("default_staff") or 1)
                    for _ev_u in (_vo_u.get("events") or []):
                        if not isinstance(_ev_u, dict) or _ev_u.get("kind") != "note" or _ev_u.get("grace"):
                            continue
                        if int(_ev_u.get("staff") or _def_u) != int(st_oct):
                            continue
                        _pm_u = re.fullmatch(r"([A-Ga-g])[#b]*(-?\d+)", str(_ev_u.get("pitch") or "").strip())
                        if _pm_u:
                            _st_written_diats.append(int(_pm_u.group(2)) * 7 + _diat_idx_8vb[_pm_u.group(1).upper()])
                _min_diat_u = min(_st_written_diats) if _st_written_diats else 0
                if gm not in _det_below_oct_gms and (int(sz_v) >= 15 or (_st_written_diats and _min_diat_u >= 4 * 7)):
                    pending_bogus_8vb_strips.append((mc, int(st_oct)))
                    _lbl_8vb = f"{sz_v}mb" if int(sz_v) >= 15 else "8vb"
                    mark_omission_alerts.append({
                        "global_m": gm,
                        "category": "grand_staff_lh_bogus_8vb_hard",
                        "message": (
                            f"M{gm} S{st_oct}: 检测到写入了低八度/低两八度 {_lbl_8vb}(shift_type='up', size={sz_v})，"
                            "但下方走廊未检出任何 8vb/15mb 虚线且该谱表处于中高音区（>=C4）！"
                            "钢琴左手下方常见的 `2 Ped.`（二踏板）绝不是 `2 8va / 15mb`；"
                            "请删掉该 octave_shift 后重存（八度虚线统一留到第 4 步 spanner-apply 按 R2 标尺核对写入）！"
                        ),
                    })
            elif st_v == "down":
                win_open_oct[st_oct] = (gm, st_v, sz_v)
                octave_shift_checks.append(
                    f"M{gm}: octave_shift has shift_type='down' (8va / 1 octave HIGHER — verify 8va is engraved and do not forget shift_type='stop' at the end hook)."
                )
                # Grand-staff LH sanity guard: high-octave 8va (shift_type='down') is ONLY printed ABOVE a staff
                # for extreme high ledger lines, NEVER below staff 2 or over low-register notes (< D4).
                # Models often misread the NEXT system's RH 8va dashed line at the bottom edge of LH as staff=2 8va!
                if job.is_grand and int(st_oct) == 2:
                    _lh_has_below_pl = any(
                        isinstance(_d0, dict)
                        and str(_d0.get("type") or "").lower() in ("octave_shift", "octave-shift")
                        and str(_d0.get("shift_type") or "").lower() == "down"
                        and int(_d0.get("staff") or 1) == 2
                        and str(_d0.get("placement") or "").lower() == "below"
                        for _d0 in _bar_dirs_all
                    )
                    _diat_idx_oct = {"C": 0, "D": 1, "E": 2, "F": 3, "G": 4, "A": 5, "B": 6}
                    _lh_low_ps: list[str] = []
                    for _vo_l in (mc.get("voices") or []):
                        if not isinstance(_vo_l, dict):
                            continue
                        _def_l = int(_vo_l.get("default_staff") or 1)
                        for _ev_l in (_vo_l.get("events") or []):
                            if not isinstance(_ev_l, dict) or _ev_l.get("kind") != "note" or _ev_l.get("grace"):
                                continue
                            if int(_ev_l.get("staff") or _def_l) != 2:
                                continue
                            _pm_l = re.fullmatch(r"([A-Ga-g])[#b]*(-?\d+)", str(_ev_l.get("pitch") or "").strip())
                            if _pm_l:
                                _dv_l = int(_pm_l.group(2)) * 7 + _diat_idx_oct[_pm_l.group(1).upper()]
                                if _dv_l < 4 * 7 + 1:  # below D4 (below treble staff lines)
                                    _lh_low_ps.append(str(_ev_l.get("pitch")))
                    if _lh_has_below_pl or _lh_low_ps:
                        mark_omission_alerts.append({
                            "global_m": gm,
                            "category": "grand_staff_lh_bogus_8va_hard",
                            "message": (
                                f"M{gm} S2(左手): 检测到给左手(staff=2)写了高八度 8va(shift_type='down')，"
                                f"但左手处于低音区（含 {', '.join(_lh_low_ps[:3]) or 'placement=below'}）！"
                                "高八度 8va 只印在谱表上方，落在钢琴左手底边的 `8----` 虚线属于下一行右手上方；"
                                "请删掉 staff=2 的 octave_shift 后重存！"
                            ),
                        })
            elif st_v == "stop":
                if st_oct in win_open_oct:
                    del win_open_oct[st_oct]
                else:
                    win_open_oct.clear()

        # Lightweight two-note alternating tremolo sanity check (fires ONLY when fTrem detected or consecutive single tremolos found)
        _has_two_note_trem = False
        for v in (mc.get("voices") or []):
            if not isinstance(v, dict):
                continue
            _prev_single_type: str | None = None
            for ev in (v.get("events") or []):
                if not isinstance(ev, dict) or ev.get("chord") or ev.get("grace"):
                    continue
                _tm, _tt = parse_tremolo(ev)
                if _tt in ("start", "stop"):
                    _has_two_note_trem = True
                    _prev_single_type = None
                elif _tm is not None and _tt == "single":
                    _nt = str(ev.get("type") or "").strip().lower()
                    if _prev_single_type is not None and _nt == _prev_single_type and _nt in ("half", "whole"):
                        tremolo_checks.append(
                            f"M{gm} voice {v.get('voice', 1)}: two consecutive {_nt} single-note tremolos written. "
                            "Verify on Image 1 whether tremolo beams actually sit BETWEEN two alternating notes/chords — "
                            "if so, use printed full-span type (e.g. 'whole') with tremolo_type:'start' and tremolo_type:'stop'!"
                        )
                    _prev_single_type = _nt
                else:
                    _prev_single_type = None
        _d4a_trem = density_by_gm.get(gm) or {}
        if int(_d4a_trem.get("det_ftrem_count") or 0) >= 1 and not _has_two_note_trem:
            tremolo_checks.append(
                f"M{gm}: Step 4a detected {int(_d4a_trem['det_ftrem_count'])} two-note tremolo mark(s) (fTrem) "
                "but JSON has no tremolo_type='start'/'stop' pair; verify on Image 1."
            )

        # Flag possible omissions in every visual profile. Never insert a mark without checking the image.
        if active_profile in ("standard", "precision", "workbuddy"):
            d4a = density_by_gm.get(gm) or {}
            if d4a:
                written_clefs = sum(1 for ac in (mc.get("attributes_changes") or []) if isinstance(ac, dict) and ac.get("clef")) + sum(
                    1
                    for _vc in (mc.get("voices") or []) if isinstance(_vc, dict)
                    for _ec in (_vc.get("events") or []) if isinstance(_ec, dict) and _ec.get("clef_before")
                )
                written_accids = 0
                written_naturals = 0
                written_curves = 0
                written_artics = 0
                written_graces = 0
                written_lyrics = 0
                written_fermatas = 0
                written_tuplets = 0
                written_dirs = _bar_dirs_all
                for v in (mc.get("voices") or []):
                    if not isinstance(v, dict):
                        continue
                    for ev in (v.get("events") or []):
                        if not isinstance(ev, dict):
                            continue
                        if ev.get("accidental"):
                            written_accids += 1
                            if str(ev.get("accidental")).strip().lower() == "natural":
                                written_naturals += 1
                        if ev.get("slurs") or ev.get("ties"):
                            written_curves += len(ev.get("slurs") or []) + len(ev.get("ties") or [])
                        if ev.get("articulations") or ev.get("ornaments") or ev.get("band_techniques") or ev.get("arpeggiate") or ev.get("tremolo"):
                            written_artics += 1
                        if (
                            ev.get("fermata")
                            or any(str(x).strip().lower() == "fermata" for x in (ev.get("articulations") or []))
                            or any(str(x).strip().lower() == "fermata" for x in (ev.get("ornaments") or []))
                        ):
                            written_fermatas += 1
                        if ev.get("tuplet"):
                            written_tuplets += 1
                        if ev.get("grace"):
                            written_graces += 1
                        if ev.get("lyrics"):
                            written_lyrics += len(ev.get("lyrics") or [])
                written_exprs = sum(
                    1 for d in written_dirs
                    if d.get("type") in ("dynamics", "wedge", "pedal", "octave_shift", "words", "metronome")
                )
                written_dyns_m = sum(1 for d in written_dirs if d.get("type") == "dynamics")
                if not job.is_unpitched and stype_low != "tab" and (not job.is_tab_pair or active_profile == "workbuddy"):
                    det_n = int(d4a.get("note_count") or 0)
                    _m_u4a = next((m for m in (u4a.get("measures") or []) if int(m.get("global_m") or 0) == gm), None)
                    _det_by_s: dict[int, int] = {}
                    _wr_by_s: dict[int, int] = {}
                    _det_ancs_by_s: dict[int, list[dict[str, Any]]] = {}
                    _wr_pitches_by_s: dict[int, list[str]] = {}
                    if _m_u4a:
                        for _a_s in (_m_u4a.get("anchors") or []):
                            if _a_s.get("kind") == "note":
                                _si = int(_a_s.get("staff") or 1)
                                if job.is_tab_pair and _si != 1:
                                    continue
                                if focus_staff_win is not None and _si != focus_staff_win:
                                    continue
                                _det_by_s[_si] = _det_by_s.get(_si, 0) + 1
                                _det_ancs_by_s.setdefault(_si, []).append(_a_s)
                    if focus_staff_win is not None and _det_by_s:
                        det_n = sum(_det_by_s.values())
                    for _v_s in (mc.get("voices") or []):
                        if not isinstance(_v_s, dict):
                            continue
                        _def_s = int(_v_s.get("default_staff") or 1)
                        for _e_s in (_v_s.get("events") or []):
                            if isinstance(_e_s, dict) and str(_e_s.get("kind") or "note").lower() == "note":
                                _es = int(_e_s.get("staff") or _def_s)
                                if job.is_tab_pair and _es != 1:
                                    continue
                                if focus_staff_win is not None and _es != focus_staff_win:
                                    continue
                                _wr_by_s[_es] = _wr_by_s.get(_es, 0) + 1
                                _wr_pitches_by_s.setdefault(_es, []).append(str(_e_s.get("pitch") or "").strip())
                    _cmp_notes_bar = _wr_by_s.get(1, 0) if job.is_tab_pair else total_notes_in_bar
                    _staff_drop_hit = (
                        active_profile == "workbuddy"
                        and any(
                            _ds >= 4 and (_ds - _wr_by_s.get(_si, 0)) >= 2 and _wr_by_s.get(_si, 0) < int(round(_ds * 0.85))
                            for _si, _ds in _det_by_s.items()
                        )
                    )
                    wb_note_drop = (
                        active_profile == "workbuddy"
                        and (
                            (det_n >= 5 and (det_n - _cmp_notes_bar) >= 2 and _cmp_notes_bar < int(round(det_n * 0.90)))
                            or _staff_drop_hit
                        )
                    )
                    if wb_note_drop or (det_n >= 10 and _cmp_notes_bar < int(det_n * 0.75)):
                        _st_tip = ""
                        _miss_tip = ""
                        if active_profile == "workbuddy":
                            if int(job.n_staves or 1) >= 2 and _det_by_s:
                                _parts_s = [
                                    f"S{si}:写了{_wr_by_s.get(si, 0)}/底稿{_det_by_s.get(si, 0)}"
                                    for si in sorted(set(_det_by_s) | set(_wr_by_s))
                                ]
                                _st_tip = f"（{', '.join(_parts_s)}）"
                            # Point out exact Copista anchors that look dropped per staff (by step+octave multiset diff)
                            _miss_parts: list[str] = []
                            for _si in sorted(_det_ancs_by_s):
                                _wr_lo: dict[str, int] = {}
                                for _wp in _wr_pitches_by_s.get(_si, []):
                                    _m_lo = re.fullmatch(r"([A-G])[#b]*(-?\d+)", _wp)
                                    _k_lo = f"{_m_lo.group(1)}{_m_lo.group(2)}" if _m_lo else _wp
                                    _wr_lo[_k_lo] = _wr_lo.get(_k_lo, 0) + 1
                                _dropped_toks: list[str] = []
                                for _a_m in _det_ancs_by_s[_si]:
                                    _pd = str(_a_m.get("pitch_draft") or "")
                                    _m_lo = re.fullmatch(r"([A-G])[#b]*(-?\d+)", _pd)
                                    _k_lo = f"{_m_lo.group(1)}{_m_lo.group(2)}" if _m_lo else _pd
                                    if _wr_lo.get(_k_lo, 0) > 0:
                                        _wr_lo[_k_lo] -= 1
                                    else:
                                        _dc = DUR_ABBREV.get(str(_a_m.get("type_draft") or ""), str(_a_m.get("type_draft") or "?"))
                                        _dropped_toks.append(f"#{_a_m.get('anchor_id')}:{_pd}/{_dc}")
                                if _dropped_toks:
                                    _miss_parts.append(f"S{_si}[{', '.join(_dropped_toks[:8])}]")
                            if _miss_parts:
                                _miss_tip = f" 疑似漏删底稿音：{' '.join(_miss_parts)}。"
                        mark_omission_alerts.append({
                            "global_m": gm,
                            "category": "note_count_drop",
                            "message": (
                                f"M{gm}: Copista 检出 ~{det_n} 个音但 JSON 仅写了 {total_notes_in_bar} 个{_st_tip}；"
                                f"{_miss_tip}禁止为了凑满拍数删音或压扁节奏，请打开微距图核对补全（若拍数超了请检查连音 tuplet 或拆成双声部 v1/v2、v5/v6）。"
                            ),
                        })
                    if int(d4a.get("mid_bar_clef_count") or 0) >= 1 and written_clefs == 0:
                        mark_omission_alerts.append({
                            "global_m": gm,
                            "category": "mid_bar_clef",
                            "message": f"M{gm}: Step 4a detected {int(d4a['mid_bar_clef_count'])} mid-bar clef(s) but attributes_changes[].clef is empty; verify on Image 1.",
                        })
                    det_ac = int(d4a.get("det_accid_count") or 0)
                    max_abs_k = max((abs(int(getattr(st, "key_fifths", 0) or 0)) for st in (getattr(job, "staves", None) or [])), default=0)
                    if det_ac >= 4 and (written_accids < max(2, int(det_ac * 0.55)) or (max_abs_k >= 3 and det_ac >= 6 and written_naturals == 0)):
                        nat_tip = " (and 0 naturals ♮ written)" if (max_abs_k >= 3 and written_naturals == 0) else ""
                        mark_omission_alerts.append({
                            "global_m": gm,
                            "category": "accidentals",
                            "message": f"M{gm}: Step 4a detected ~{det_ac} accidentals but JSON only has {written_accids}{nat_tip}; inspect every notehead on Image 1 for naturals ♮ and accidentals.",
                        })
                if int(d4a.get("det_curve_count") or 0) >= 2 and written_curves == 0:
                    mark_omission_alerts.append({
                        "global_m": gm,
                        "category": "slurs_ties",
                        "message": f"M{gm}: Step 4a detected ~{int(d4a['det_curve_count'])} curves but slurs/ties count is 0; check Image 1 and add slurs/ties.",
                    })
                _hi_det_dyns = [
                    str(dd.get("value") or "").strip()
                    for dd in (d4a.get("det_dynamics") or [])
                    if isinstance(dd, dict) and float(dd.get("conf") or 0.0) >= 0.65 and str(dd.get("value") or "").strip()
                ]
                if _hi_det_dyns and written_dyns_m == 0:
                    mark_omission_alerts.append({
                        "global_m": gm,
                        "category": "dynamics_missing",
                        "message": f"M{gm}: Copista 高置信检出力度 [{'/'.join(_hi_det_dyns[:4])}] 但 JSON 中 dynamics 为 0（写了文字 div. 等不代替力度记号）；请核对原图补上 directions_before 力度记号。",
                    })
                elif int(d4a.get("det_expr_count") or 0) >= 1 and written_exprs == 0:
                    mark_omission_alerts.append({
                        "global_m": gm,
                        "category": "dynamics_wedges_expr",
                        "message": f"M{gm}: Step 4a detected {int(d4a['det_expr_count'])} expression/dynamic/wedge mark(s) but none written; verify on Image 1.",
                    })
                if int(d4a.get("det_artic_count") or 0) >= 1 and written_artics == 0:
                    mark_omission_alerts.append({
                        "global_m": gm,
                        "category": "articulations",
                        "message": f"M{gm}: Step 4a detected ~{int(d4a['det_artic_count'])} articulations/accents/staccatos but none written; verify on Image 1.",
                    })
                if int(d4a.get("grace_count") or 0) >= 1 and written_graces == 0 and not job.is_unpitched:
                    mark_omission_alerts.append({
                        "global_m": gm,
                        "category": "grace_notes",
                        "message": f"M{gm}: Step 4a detected {int(d4a['grace_count'])} grace note(s) but none written; verify on Image 1.",
                    })
                if is_vocal and total_notes_in_bar >= 2 and float(d4a.get("ink_ratio_corridor") or 0.0) >= 0.03 and written_lyrics == 0:
                    mark_omission_alerts.append({
                        "global_m": gm,
                        "category": "lyrics",
                        "message": f"M{gm}: vocal staff has corridor ink below/above staff but lyrics count is 0; check Image 1 for sung lyrics.",
                    })
                if active_profile == "workbuddy" and not job.is_unpitched and stype_low != "tab":
                    _written_dbl_acc = sum(
                        1
                        for _v_da in (mc.get("voices") or [])
                        if isinstance(_v_da, dict)
                        for _e_da in (_v_da.get("events") or [])
                        if isinstance(_e_da, dict)
                        and (
                            str(_e_da.get("accidental") or "").strip().lower() in ("flat-flat", "double-sharp")
                            or "bb" in str(_e_da.get("pitch") or "")
                            or "##" in str(_e_da.get("pitch") or "")
                        )
                    )
                    if (int(d4a.get("det_dflat_count") or 0) >= 1 or int(d4a.get("det_dsharp_count") or 0) >= 1) and _written_dbl_acc == 0:
                        mark_omission_alerts.append({
                            "global_m": gm,
                            "category": "double_accidentals",
                            "message": f"M{gm}: Copista 疑似检出重降号(bb)/重升号(×)，请核对微距图确认；以图像实际印刷升降号为准，若图上确为单升/单降/还原号，维持你的视觉判断即可。",
                        })
                    if int(d4a.get("det_fermata_hi_count") or 0) >= 1 and written_fermatas == 0:
                        mark_omission_alerts.append({
                            "global_m": gm,
                            "category": "fermata",
                            "message": f"M{gm}: Copista 高置信检出延长号(fermata)但 JSON 未写，请核对图片；若图上实际无延长号则忽略。",
                        })
                    _ttypes = list(d4a.get("det_tuplet_types") or [])
                    if (int(d4a.get("det_tuplet_hi_count") or 0) >= 1 or _ttypes) and written_tuplets == 0:
                        _ts_desc = "/".join(str(x) for x in _ttypes) + "连音" if _ttypes else "连音"
                        mark_omission_alerts.append({
                            "global_m": gm,
                            "category": "tuplets",
                            "message": f"M{gm}: Copista 检出{_ts_desc}候选但 JSON 未写 tuplet，请核对图片；若图上仅为指法数字则忽略。",
                        })
                    _det_gr = int(d4a.get("grace_count") or 0)
                    if written_graces >= _det_gr + 2 and (int(d4a.get("det_tuplet_count") or 0) >= 1 or _ttypes) and written_tuplets == 0:
                        mark_omission_alerts.append({
                            "global_m": gm,
                            "category": "excess_grace_vs_tuplet",
                            "message": f"M{gm}: 你写了 {written_graces} 个倚音(比底稿 {_det_gr} 个多出 {written_graces - _det_gr} 个)且未写 tuplet，请核对是否误把正拍连音标成了 grace:true 凑拍数。",
                        })
                    _locked_ts = locked_meter_map.get(gm)
                    _cur_written_ts = str(mc.get("time_sig") or active_ts_scan or "").strip()
                    if _locked_ts and _locked_ts != "unmeasured" and not mc.get("unmeasured") and _cur_written_ts and _cur_written_ts != _locked_ts:
                        meter_issues.append(
                            f"M{gm}: 写了 time_sig={_cur_written_ts}，与跨声部锁定的拍号基准 {_locked_ts} 冲突；"
                            "请保持锁定拍号并检查是否漏写三连音/五连音/六连音 tuplet。"
                        )
                    # Diatonic pitch-lock guard (normal 5-line range, no mid-bar clef switch):
                    # Adding genuinely missed notes is 100% allowed; changing accidentals (#/b/bb/♮) is 100% allowed;
                    # mutating an existing Copista note's letter+octave (e.g. D3 -> D4) is caught & blocked!
                    if int(d4a.get("mid_bar_clef_count") or 0) == 0 and written_clefs == 0 and _m_u4a:
                        _cop_diat: dict[str, int] = {}
                        for _a_d in (_m_u4a.get("anchors") or []):
                            if _a_d.get("kind") != "note":
                                continue
                            if job.is_tab_pair and int(_a_d.get("staff") or 1) != 1:
                                continue
                            _mp_d = re.fullmatch(r"([A-G])[#b]*(-?\d+)", str(_a_d.get("pitch_draft") or ""))
                            if _mp_d:
                                _dk = f"{_mp_d.group(1)}{_mp_d.group(2)}"
                                _cop_diat[_dk] = _cop_diat.get(_dk, 0) + 1
                        _wr_diat: dict[str, int] = {}
                        for _v_d in (mc.get("voices") or []):
                            if not isinstance(_v_d, dict):
                                continue
                            _def_sd = int(_v_d.get("default_staff") or 1)
                            for _e_d in (_v_d.get("events") or []):
                                if isinstance(_e_d, dict) and str(_e_d.get("kind") or "note").lower() == "note":
                                    if job.is_tab_pair and int(_e_d.get("staff") or _def_sd) != 1:
                                        continue
                                    _mp_w = re.fullmatch(r"([A-G])[#b]*(-?\d+)", str(_e_d.get("pitch") or "").strip())
                                    if _mp_w:
                                        _wk = f"{_mp_w.group(1)}{_mp_w.group(2)}"
                                        _wr_diat[_wk] = _wr_diat.get(_wk, 0) + 1
                        _miss_diat: list[str] = []
                        _extra_diat: list[str] = []
                        for _k_d in sorted(set(_cop_diat) | set(_wr_diat)):
                            _diff_d = _cop_diat.get(_k_d, 0) - _wr_diat.get(_k_d, 0)
                            if _diff_d > 0:
                                _miss_diat.extend([_k_d] * _diff_d)
                            elif _diff_d < 0:
                                _extra_diat.extend([_k_d] * (-_diff_d))
                        if _miss_diat and _extra_diat:
                            _tab_extra_tip = "（双谱表 TAB 请先锁定 S1 音位，再用标准调弦反推正确 S2 弦号，勿把看偏的弦号反改回 S1！）" if job.is_tab_pair else ""
                            mark_omission_alerts.append({
                                "global_m": gm,
                                "category": "diatonic_pitch_drift",
                                "message": (
                                    f"M{gm}: 线间音位漂移！无中途换谱号，底稿原有音位 [{', '.join(_miss_diat[:6])}] 被改成了 [{', '.join(_extra_diat[:6])}]；"
                                    f"请锁定保留 Copista 底稿的字母与八度，只审校升降号(#/b/bb/♮)并允许新增漏检音。{_tab_extra_tip}"
                                ),
                            })
                    # Universal hollow-vs-filled printed duration-family lock (workbuddy):
                    # Copista reliably distinguishes hollow white noteheads (whole/half) from filled black noteheads
                    # (quarter/eighth/16th/32nd). Catch weak models turning `half` -> `quarter.` or crushing `quarter` -> `16th` to fudge beats!
                    if _m_u4a:
                        _cop_hollow = 0
                        _cop_q = 0
                        _cop_sub16 = 0
                        _ts_du = str(mc.get("time_sig") or "").strip()
                        _is_unm_du = bool(mc.get("unmeasured")) or (_ts_du.lower() == "unmeasured")
                        _pt_du = _parse_meter_fraction(_ts_du) if (_ts_du and not _is_unm_du) else None
                        _bq_du = float(_pt_du[2]) if _pt_du else None
                        _ancs_du = _normalize_polyphonic_bar_anchors(
                            gm,
                            list(_m_u4a.get("anchors") or []),
                            bar_q=_bq_du,
                            is_unmeasured=_is_unm_du,
                            staves_matched=(u4a.get("staves_matched") or []) if isinstance(u4a, dict) else None,
                        )
                        for _a_du in _ancs_du:
                            if _a_du.get("kind") != "note" or _a_du.get("grace"):
                                continue
                            if focus_staff_win is not None and int(_a_du.get("staff") or 1) != focus_staff_win:
                                continue
                            if job.is_tab_pair and int(_a_du.get("staff") or 1) != 1:
                                continue
                            _td_a = str(_a_du.get("type_draft") or "").strip().lower()
                            if _td_a in ("whole", "half"):
                                _cop_hollow += 1
                            elif _td_a == "quarter":
                                _cop_q += 1
                            elif _td_a in ("16th", "32nd", "64th"):
                                _cop_sub16 += 1
                        _wr_hollow = 0
                        _wr_q = 0
                        _wr_sub16 = 0
                        for _v_du in (mc.get("voices") or []):
                            if not isinstance(_v_du, dict):
                                continue
                            _def_sdu = int(_v_du.get("default_staff") or 1)
                            for _e_du in (_v_du.get("events") or []):
                                if not isinstance(_e_du, dict) or str(_e_du.get("kind") or "note").lower() != "note" or _e_du.get("grace"):
                                    continue
                                if job.is_tab_pair and int(_e_du.get("staff") or _def_sdu) != 1:
                                    continue
                                _td_w = str(_e_du.get("type") or "").strip().lower()
                                if _td_w in ("whole", "half"):
                                    _wr_hollow += 1
                                elif _td_w == "quarter":
                                    _wr_q += 1
                                elif _td_w in ("16th", "32nd", "64th"):
                                    _wr_sub16 += 1
                        _dur_drift_reasons: list[str] = []
                        if _cop_hollow >= 1 and _wr_hollow < _cop_hollow:
                            _dur_drift_reasons.append(f"空心白符头(half/whole)底稿有{_cop_hollow}个但你只写了{_wr_hollow}个")
                        if _cop_q >= 2 and (_cop_q - _wr_q) >= 2 and (_wr_sub16 - _cop_sub16) >= 2:
                            _dur_drift_reasons.append(f"四分音符底稿有{_cop_q}个被压扁成了16分/32分(仅写了{_wr_q}个四分)")
                        if _dur_drift_reasons:
                            mark_omission_alerts.append({
                                "global_m": gm,
                                "category": "duration_family_drift",
                                "message": (
                                    f"M{gm}: 印刷时值大类被篡改（{'；'.join(_dur_drift_reasons)}）！"
                                    "严禁把二分白符头改成附点四分、或把四分音符压成十六分凑拍数；请恢复原印刷时值，拍数超了请补写连音 tuplet 或拆成多声部(v1/v2、v5/v6)！"
                                ),
                            })
                        # Rest duration drift diagnostic: when a bar has beat underfull/overfull AND restoring Copista's draft rests closes the beat deficit
                        _beat_errs_r = [
                            bi for bi in (vrep.get("issues") or [])
                            if isinstance(bi, dict) and bi.get("code") in ("beat_underfull", "beat_overfull")
                        ]
                        if _beat_errs_r:
                            _rdur_map = {
                                "whole": 4.0, "half": 2.0, "quarter": 1.0,
                                "eighth": 0.5, "16th": 0.25, "32nd": 0.125, "64th": 0.0625,
                            }
                            def _rest_q_val(tp: str, dt: int) -> float:
                                bq = _rdur_map.get(str(tp or "").strip().lower(), 0.0)
                                if bq <= 0.0:
                                    return 0.0
                                return bq * (1.75 if dt >= 2 else (1.5 if dt == 1 else 1.0))
                            _cop_rests_r = [
                                (str(_ar.get("type_draft") or "").strip().lower(), int(_ar.get("dots") or 0))
                                for _ar in (_m_u4a.get("anchors") or [])
                                if _ar.get("kind") == "rest" and _ar.get("type_draft")
                                and (not job.is_tab_pair or int(_ar.get("staff") or 1) == 1)
                            ]
                            if _cop_rests_r:
                                _cop_rq = sum(_rest_q_val(t, d) for t, d in _cop_rests_r)
                                for _be in _beat_errs_r:
                                    _v_be = int(_be.get("voice") or 1)
                                    _vb_be = next(
                                        (vb for vb in (vrep.get("voice_beats") or []) if isinstance(vb, dict) and int(vb.get("voice") or 1) == _v_be),
                                        None,
                                    )
                                    if not _vb_be:
                                        continue
                                    _diff_be = float(_vb_be.get("actual_float") or 0.0) - float(_vb_be.get("expected_float") or 0.0)
                                    _v_obj_be = next(
                                        (v for v in (mc.get("voices") or []) if isinstance(v, dict) and int(v.get("voice") or 1) == _v_be),
                                        None,
                                    )
                                    if not _v_obj_be:
                                        continue
                                    _wr_rests_r = [
                                        (str(_er.get("type") or "").strip().lower(), int(_er.get("dots") or 0))
                                        for _er in (_v_obj_be.get("events") or [])
                                        if isinstance(_er, dict) and str(_er.get("kind") or "").strip().lower() == "rest" and _er.get("type")
                                    ]
                                    _wr_rq = sum(_rest_q_val(t, d) for t, d in _wr_rests_r)
                                    _r_delta = _wr_rq - _cop_rq
                                    if abs(_r_delta) >= 0.12 and (abs(_diff_be - _r_delta) <= 0.05 or abs(_diff_be - _r_delta) <= abs(_diff_be) * 0.25):
                                        _cop_r_lbl = ", ".join(f"{t}{'.' * d}" for t, d in _cop_rests_r[:6])
                                        _wr_r_lbl = ", ".join(f"{t}{'.' * d}" for t, d in _wr_rests_r[:6]) or "无"
                                        mark_omission_alerts.append({
                                            "global_m": gm,
                                            "category": "rest_duration_drift",
                                            "message": (
                                                f"M{gm}: 休止符时值改偏导致节拍偏差({ _diff_be:+.3g} 拍)！"
                                                f"底稿休止符序列为 [{_cop_r_lbl}]（共 {_cop_rq:g} 拍），你改成了 [{_wr_r_lbl}]（共 {_wr_rq:g} 拍），"
                                                f"差值正好 {_r_delta:+.3g} 拍；请核对原图休止符（勿把细窄的四分休止符 quarter 误看成十六分休止符 16th）并恢复正确时值！"
                                            ),
                                        })
                                        break
                        # Soft guard: Copista detected >=6 32nd notes (often 2 beams + 1 tremolo slash) and agent doubled all to 16th without adding tremolo:1
                        _cop_32_atk = sum(
                            1 for _a_tr in (_m_u4a.get("anchors") or [])
                            if _a_tr.get("kind") == "note" and not _a_tr.get("grace") and not _a_tr.get("chord")
                            and str(_a_tr.get("type_draft") or "").strip().lower() == "32nd"
                            and (not job.is_tab_pair or int(_a_tr.get("staff") or 1) == 1)
                        )
                        if _cop_32_atk >= 6:
                            _wr_16_atk = 0
                            _wr_32_atk = 0
                            _wr_trem_atk = 0
                            for _v_tr in (mc.get("voices") or []):
                                if not isinstance(_v_tr, dict):
                                    continue
                                for _e_tr in (_v_tr.get("events") or []):
                                    if not isinstance(_e_tr, dict) or _e_tr.get("grace") or _e_tr.get("chord"):
                                        continue
                                    if str(_e_tr.get("kind") or "note").strip().lower() != "note":
                                        continue
                                    _et_tr = str(_e_tr.get("type") or "").strip().lower()
                                    if _et_tr == "16th":
                                        _wr_16_atk += 1
                                    elif _et_tr == "32nd":
                                        _wr_32_atk += 1
                                    if _e_tr.get("tremolo"):
                                        _wr_trem_atk += 1
                            if _wr_32_atk == 0 and _wr_trem_atk == 0 and _wr_16_atk >= max(6, int(_cop_32_atk * 0.7)):
                                mark_omission_alerts.append({
                                    "global_m": gm,
                                    "category": "tremolo_dropped_after_halving",
                                    "message": (
                                        f"M{gm}: 底稿原本将 {_cop_32_atk} 个连杠音符识别为 32nd（常见于双符杠 + 每根符干一条震音短横），"
                                        f"你已将其还原为 {_wr_16_atk} 个 16th 来对齐拍数，但全部漏写了 tremolo；"
                                        "请复看原图确认符干上是否有孤立短横震音记号，若有请补上 \"tremolo\":1（若原图确无震音短横则维持原样）。"
                                    ),
                                })
                    _written_arpegs = sum(
                        1
                        for _v_ar in (mc.get("voices") or [])
                        if isinstance(_v_ar, dict)
                        for _e_ar in (_v_ar.get("events") or [])
                        if isinstance(_e_ar, dict) and _e_ar.get("arpeggiate")
                    )
                    if int(d4a.get("det_arpeg_count") or 0) >= 1 and _written_arpegs == 0:
                        mark_omission_alerts.append({
                            "global_m": gm,
                            "category": "arpeggiate",
                            "message": f"M{gm}: Copista 检出 {int(d4a['det_arpeg_count'])} 处琶音波浪但 JSON 中 arpeggiate 为 0；请核对图片给滚奏和弦的每个音加上 arpeggiate:true。",
                        })
                    # Detect adjacent identical pitches (including chords!) linked by slurs instead of ties
                    _slur_tie_hits: list[str] = []
                    for _v_st in (mc.get("voices") or []):
                        if not isinstance(_v_st, dict):
                            continue
                        _clusters_st: list[list[tuple[str, bool, bool, bool]]] = []
                        for _ev_st in (_v_st.get("events") or []):
                            if not isinstance(_ev_st, dict):
                                continue
                            _ek = str(_ev_st.get("kind") or "note").strip().lower()
                            if _ek != "note":
                                _clusters_st.append([])  # rest breaks adjacency
                                continue
                            if _ev_st.get("grace"):
                                continue
                            _p_cur = str(_ev_st.get("pitch") or "").strip()
                            _has_sl = bool(_ev_st.get("slurs"))
                            _has_ti_s = any(str(t).strip().lower() == "start" for t in (_ev_st.get("ties") or []))
                            _has_ti_e = any(str(t).strip().lower() == "stop" for t in (_ev_st.get("ties") or []))
                            _item_st = (_p_cur, _has_sl, _has_ti_s, _has_ti_e)
                            if _ev_st.get("chord") and _clusters_st and _clusters_st[-1]:
                                _clusters_st[-1].append(_item_st)
                            else:
                                _clusters_st.append([_item_st])
                        for _ci in range(1, len(_clusters_st)):
                            _prev_cl = _clusters_st[_ci - 1]
                            _cur_cl = _clusters_st[_ci]
                            if not _prev_cl or not _cur_cl:
                                continue
                            _prev_has_sl = any(x[1] for x in _prev_cl)
                            _cur_has_sl = any(x[1] for x in _cur_cl)
                            if not (_prev_has_sl or _cur_has_sl):
                                continue
                            _prev_by_p = {x[0]: x for x in _prev_cl if x[0]}
                            for _pc, _slc, _tsc, _tec in _cur_cl:
                                if _pc and _pc in _prev_by_p:
                                    _pp, _slp, _tsp, _tep = _prev_by_p[_pc]
                                    if not (_tsp or _tec):
                                        _slur_tie_hits.append(_pc)
                    if _slur_tie_hits:
                        mark_omission_alerts.append({
                            "global_m": gm,
                            "category": "slur_instead_of_tie",
                            "message": f"M{gm}: 相邻同音高({'/'.join(dict.fromkeys(_slur_tie_hits[:4]))})之间写了 slurs 而未写 ties，请把同音弧线改写成 ties:[\"start\"]/[\"stop\"]（不要留在 slurs 里）。",
                        })
                    # Gate 4 (WorkBuddy soft guard): detect 8+16+16 or fabricated-attack fudge on evenly spaced unprinted tuplet/tremolo bars
                    if err <= 0.05 and not job.is_tab_pair and _m_u4a:
                        _ts_cur_fg = str(mc.get("time_sig") or active_ts_scan or fallback_ts or "").strip()
                        _fudge_msg = _detect_implicit_tuplet_fudge(
                            mc,
                            _ts_cur_fg,
                            list(_m_u4a.get("anchors") or []),
                            prev_tuplet=prev_tuplet_scan,
                            has_det_tuplet=(int(d4a.get("det_tuplet_count") or 0) >= 1 or bool(d4a.get("det_tuplet_types"))),
                            det_tuplet_types=[int(x) for x in (d4a.get("det_tuplet_types") or []) if str(x).isdigit()],
                        )
                        if _fudge_msg:
                            mark_omission_alerts.append({
                                "global_m": gm,
                                "category": "implicit_tuplet_or_tremolo",
                                "message": f"M{gm}: {_fudge_msg}",
                            })
                    # Cross-bar beamed tremolo simile soft reminder (1-time check only, never hard-locks)
                    if prev_beamed_tremolo_scan >= 1 and not job.is_tab_pair:
                        _beamed_cnt_m = sum(
                            1
                            for _v_bt in (mc.get("voices") or [])
                            if isinstance(_v_bt, dict)
                            for _e_bt in (_v_bt.get("events") or [])
                            if isinstance(_e_bt, dict)
                            and not _e_bt.get("grace")
                            and not _e_bt.get("chord")
                            and str(_e_bt.get("kind") or "note").strip().lower() == "note"
                            and str(_e_bt.get("type") or "").strip().lower() in ("eighth", "16th", "32nd")
                        )
                        _written_tr_m = sum(
                            1
                            for _v_bt in (mc.get("voices") or [])
                            if isinstance(_v_bt, dict)
                            for _e_bt in (_v_bt.get("events") or [])
                            if isinstance(_e_bt, dict) and _e_bt.get("tremolo")
                        )
                        if _beamed_cnt_m >= 6 and _written_tr_m == 0:
                            mark_omission_alerts.append({
                                "global_m": gm,
                                "category": "beamed_tremolo_simile",
                                "message": (
                                    f"M{gm}: 前一小节含连续带符杠单音震音（tremolo:{prev_beamed_tremolo_scan}），"
                                    f"本小节有 {_beamed_cnt_m} 个密集连杠音符但未写 tremolo；请复看微距图核对符杠旁每根符干上是否延续断开的震音短横（若本小节已取消震音则维持原样）。"
                                ),
                            })

        if active_profile == "workbuddy" and not bool(getattr(job, "is_unpitched", False)):
            _inst_low = f"{getattr(job, 'instrument', '')} {getattr(job, 'label_zh', '')}".lower()
            _is_timp_like = any(k in _inst_low for k in ("timpani", "timp", "pauken", "定音鼓"))
            _det_trill_m = int((density_by_gm.get(gm) or {}).get("det_trill_count") or 0)
            _has_trem3_m = any(
                isinstance(_e_tt, dict)
                and (
                    (isinstance(_e_tt.get("tremolo"), int) and int(_e_tt.get("tremolo") or 0) >= 3)
                    or (isinstance(_e_tt.get("tremolo"), dict) and int(_e_tt.get("tremolo", {}).get("marks") or 0) >= 3)
                )
                for _v_tt in (mc.get("voices") or [])
                if isinstance(_v_tt, dict)
                for _e_tt in (_v_tt.get("events") or [])
            )
            _has_trill_m = any(
                isinstance(_e_tt, dict)
                and (
                    bool(_e_tt.get("trill"))
                    or any("trill" in str(_ox).lower() for _ox in (_e_tt.get("ornaments") or []))
                )
                for _v_tt in (mc.get("voices") or [])
                if isinstance(_v_tt, dict)
                for _e_tt in (_v_tt.get("events") or [])
            )
            if _has_trem3_m and not _has_trill_m and (_is_timp_like or _det_trill_m >= 1):
                mark_omission_alerts.append({
                    "global_m": gm,
                    "category": "trill_vs_tremolo",
                    "message": (
                        f"M{gm}: 写了 tremolo:3 震音斜杠但未写颤音；请复看原图确认符干上是否真的印了三条斜杠。"
                        f"若原谱印的是 tr 与波浪线（常见于定音鼓滚奏），请照原谱改写为 \"trill\":\"start\"/\"stop\" 并删去 tremolo:3，"
                        f"同时核对原谱真实时值（如附点全音符 whole. 不要拆改成多个二分音符）；若原图确实印了三条震音斜杠则维持原样。"
                    ),
                })

        if active_profile == "workbuddy":
            _cur_tup_m = _extract_last_tuplet_from_measure(mc)
            if _cur_tup_m is not None:
                prev_tuplet_scan = _cur_tup_m
            elif total_notes_in_bar > 0:
                prev_tuplet_scan = None
            _cur_bt_m = _extract_beamed_tremolo_from_measure(mc)
            if _cur_bt_m >= 1:
                prev_beamed_tremolo_scan = _cur_bt_m
            elif total_notes_in_bar > 0:
                prev_beamed_tremolo_scan = 0

        # Specialist #1 (Extreme Ledger-Line Run -> Missed Mid-Bar Clef / 8va / 8vb) & Specialist #2 (Beat Error -> 4x Beam-Count Zoom)
        if active_profile == "workbuddy" and not job.is_unpitched and stype_low != "tab" and not job.is_tab_pair:
            _mid_ac_by_st_idx: dict[tuple[int, int], str] = {}
            for _ac_s in (mc.get("attributes_changes") or []):
                if not isinstance(_ac_s, dict) or not _ac_s.get("clef"):
                    continue
                _st_ac = int(_ac_s.get("staff") or 1)
                _ei_ac = int(_ac_s.get("at_event_idx") or 0)
                if _ei_ac <= 0:
                    active_clef_scan[_st_ac] = str(_ac_s["clef"])
                else:
                    _mid_ac_by_st_idx[(_st_ac, _ei_ac)] = str(_ac_s["clef"])

            _bar_ancs_sp = anchors_by_gm.get(gm) or []
            _bar_mi_sp = int(gm) - int(job.global_m_start)
            _mx0_sp = float(job.measure_boxes[_bar_mi_sp][0] - job.clean_bbox_px[0]) if 0 <= _bar_mi_sp < len(job.measure_boxes or []) else 0.0
            _mx1_sp = float(job.measure_boxes[_bar_mi_sp][1] - job.clean_bbox_px[0]) if 0 <= _bar_mi_sp < len(job.measure_boxes or []) else 100.0

            _extreme_triggered_st: set[int] = set()
            # Index Step 4a mid-bar clef_events for this measure by local staff so specialist crop & HARD_FIX anchor directly onto dropped clefs!
            _s4a_mid_clefs_by_st: dict[int, list[dict[str, Any]]] = {}
            for _sm_ce in (u4a.get("staves_matched") or []):
                if not isinstance(_sm_ce, dict):
                    continue
                _st_ce_i = int(_sm_ce.get("staff_local_idx") or 1)
                for _ce_r in (_sm_ce.get("clef_events") or []):
                    if (
                        isinstance(_ce_r, dict)
                        and not _ce_r.get("is_bar_start")
                        and int(_ce_r.get("global_m") or 0) == int(gm)
                        and _ce_r.get("clef")
                    ):
                        _s4a_mid_clefs_by_st.setdefault(_st_ce_i, []).append(_ce_r)

            for _v_sp in (mc.get("voices") or []):
                if not isinstance(_v_sp, dict):
                    continue
                _def_st_sp = int(_v_sp.get("default_staff") or 1)
                _v_cl_map = dict(active_clef_scan)
                _evs_sp = list(_v_sp.get("events") or [])
                _ext_run: dict[tuple[int, str], list[tuple[int, int, str, int, str]]] = {}
                _onset_cnt_by_st: dict[int, int] = {}
                for _ei_sp, _ev_sp in enumerate(_evs_sp):
                    if not isinstance(_ev_sp, dict):
                        continue
                    _st_ev = int(_ev_sp.get("staff") or _def_st_sp)
                    if _ev_sp.get("clef_before"):
                        _v_cl_map[_st_ev] = str(_ev_sp["clef_before"])
                    if (_st_ev, _ei_sp) in _mid_ac_by_st_idx:
                        _v_cl_map[_st_ev] = _mid_ac_by_st_idx[(_st_ev, _ei_sp)]
                    if str(_ev_sp.get("kind") or "note").lower() != "note" or _ev_sp.get("grace") or _ev_sp.get("chord"):
                        continue
                    _cur_onset_i = _onset_cnt_by_st.get(_st_ev, 0)
                    _onset_cnt_by_st[_st_ev] = _cur_onset_i + 1
                    _p_ev = str(_ev_sp.get("pitch") or "").strip()
                    _cl_now = _v_cl_map.get(_st_ev, "G2")
                    _pos_now = _diat_pos_in_clef(_p_ev, _cl_now)
                    if _pos_now is None:
                        continue
                    _oct_open = win_open_oct.get(_st_ev)
                    _is_low_ext = (_pos_now <= -10) and not (_oct_open and _oct_open[1] == "up")
                    _is_high_ext = (_pos_now >= 10) and not (_oct_open and _oct_open[1] == "down")
                    for _dk_e, _is_hit in (("low", _is_low_ext), ("high", _is_high_ext)):
                        if _is_hit:
                            _ext_run.setdefault((_st_ev, _dk_e), []).append((_ei_sp, _cur_onset_i, _p_ev, _pos_now, _cl_now))
                        else:
                            _ext_run[(_st_ev, _dk_e)] = []
                        if len(_ext_run.get((_st_ev, _dk_e)) or []) >= 3 and _st_ev not in _extreme_triggered_st:
                            _run_hit = _ext_run[(_st_ev, _dk_e)]
                            _first_onset = _run_hit[0][1]
                            _st_anc_xs = sorted(
                                float(_a_x.get("cx_clean") or 0.0)
                                for _a_x in _bar_ancs_sp
                                if _a_x.get("kind") == "note" and int(_a_x.get("staff") or 1) == _st_ev and not _a_x.get("chord")
                            )
                            if _st_anc_xs:
                                _anc_i_est = min(len(_st_anc_xs) - 1, max(0, _first_onset))
                                _x_est = _st_anc_xs[_anc_i_est]
                            else:
                                _frac_pos = _run_hit[0][0] / max(1.0, float(len(_evs_sp)))
                                _x_est = _mx0_sp + _frac_pos * max(1.0, _mx1_sp - _mx0_sp)
                            _extreme_triggered_st.add(_st_ev)
                            _s_ps = "/".join(x[2] for x in _run_hit[:4])
                            # Check if Step 4a detected a mid-bar clef earlier on this staff that fixes these extreme ledger lines!
                            _matched_ce: dict[str, Any] | None = None
                            _matched_ce_clef = ""
                            for _ce_cand in sorted(_s4a_mid_clefs_by_st.get(_st_ev) or [], key=lambda c: float(c.get("cx_clean") or 0.0)):
                                _c_cl = str(_ce_cand.get("clef") or "").strip()
                                _c_cx = float(_ce_cand.get("cx_clean") or 0.0)
                                if not _c_cl or _c_cl == _run_hit[0][4] or _c_cx > _x_est + 30.0:
                                    continue
                                _fixed_n = 0
                                for _rh in _run_hit:
                                    _p_new = _diat_pos_in_clef(_rh[2], _c_cl)
                                    if _p_new is not None and abs(_p_new) <= 8 and abs(_p_new) <= abs(_rh[3]) - 4:
                                        _fixed_n += 1
                                if _fixed_n >= 2:
                                    _matched_ce = _ce_cand
                                    _matched_ce_clef = _c_cl
                            _sp_req: dict[str, Any] = {
                                "kind": "ledger_clef_8va",
                                "staff": _st_ev,
                                "direction": _dk_e,
                                "x_start": _x_est,
                                "cur_clef": _run_hit[0][4],
                                "count": len(_run_hit),
                                "sample_pitches": [x[2] for x in _run_hit[:4]],
                            }
                            if _matched_ce is not None:
                                _sp_req["clef_hint_x"] = float(_matched_ce.get("cx_clean") or _x_est)
                                _sp_req["clef_hint"] = _matched_ce_clef
                            specialist_requests_by_gm.setdefault(gm, []).append(_sp_req)
                            if _matched_ce is not None:
                                _bef_aid = _matched_ce.get("before_anchor_id")
                                _bef_p = next(
                                    (str(_aa.get("pitch_draft") or "") for _aa in _bar_ancs_sp if _bef_aid is not None and _aa.get("anchor_id") == _bef_aid),
                                    "",
                                )
                                _at_lbl = f"（在 {_bef_p} 之前）" if _bef_p else ""
                                pending_midbar_clef_restores.append((_evs_sp, _run_hit[0][0], _matched_ce_clef, _bef_p))
                                mark_omission_alerts.append({
                                    "global_m": gm,
                                    "category": "dropped_mid_bar_clef_hard",
                                    "message": (
                                        f"M{gm} S{_st_ev}: 底稿检出中途换谱号 {_matched_ce_clef}{_at_lbl}，但当前 JSON 漏写 clef_before:'{_matched_ce_clef}'，"
                                        f"导致后续 {_s_ps} 在 {_run_hit[0][4]} 谱号下出现 3 条以上极端加线（换入 {_matched_ce_clef} 即回归谱表内）！"
                                        f"请查看 specialist_zoom_path 特写核实并在对应音符补回 \"clef_before\":\"{_matched_ce_clef}\" 后重存！"
                                    ),
                                })
                            else:
                                _hint_cl = "中途低音谱号(clef_before:'F4')或 8vb" if _dk_e == "low" else "中途高音/次中音谱号(clef_before:'G2'/'C4')或上方 8va(octave_shift:down)"
                                mark_omission_alerts.append({
                                    "global_m": gm,
                                    "category": "extreme_ledger_clef_or_8va",
                                    "message": (
                                        f"M{gm} S{_st_ev}: 在当前 {_run_hit[0][4]} 谱号下连续出现 {len(_run_hit)} 个 3 条以上加线极端音（{_s_ps}），"
                                        f"极可能在该处之前漏写了{_hint_cl}！请查看 specialist_zoom_path 特写图核实。"
                                    ),
                                })
                if _v_sp is (mc.get("voices") or [None])[0]:
                    active_clef_scan.update(_v_cl_map)

            # Universal split-unison chord diagnostic: two identical pitch strings in the same chord on a piano/keyboard
            # (e.g. E#4 + E#4) almost always means one notehead carries ♮ or # (e.g. E♮4 + E#4).
            _dup_chords_gm: list[str] = []
            for _v_dp in (mc.get("voices") or []):
                if not isinstance(_v_dp, dict):
                    continue
                _vid_dp = int(_v_dp.get("voice") or 1)
                _cur_ps: list[str] = []
                _onset_dp = -1
                for _ev_dp in (_v_dp.get("events") or []):
                    if not isinstance(_ev_dp, dict) or _ev_dp.get("kind") != "note" or _ev_dp.get("grace"):
                        continue
                    _p_dp = str(_ev_dp.get("pitch") or "").strip().upper()
                    if not _ev_dp.get("chord"):
                        if len(_cur_ps) >= 2:
                            _seen_dp: set[str] = set()
                            for _px in _cur_ps:
                                if _px in _seen_dp:
                                    _dup_chords_gm.append(f"v{_vid_dp}#{_onset_dp}({_px}+{_px})")
                                    break
                                _seen_dp.add(_px)
                        _onset_dp += 1
                        _cur_ps = [_p_dp] if _p_dp else []
                    elif _p_dp:
                        _cur_ps.append(_p_dp)
                if len(_cur_ps) >= 2:
                    _seen_dp = set()
                    for _px in _cur_ps:
                        if _px in _seen_dp:
                            _dup_chords_gm.append(f"v{_vid_dp}#{_onset_dp}({_px}+{_px})")
                            break
                        _seen_dp.add(_px)
            if _dup_chords_gm:
                mark_omission_alerts.append({
                    "global_m": gm,
                    "category": "duplicate_pitch_in_chord",
                    "message": (
                        f"M{gm}: 同和弦出现重复音名 {', '.join(_dup_chords_gm[:3])}，"
                        "钢琴分裂同音和弦通常左侧音符带还原号 ♮ 或变音号，建议对该处局部放大核对 1 次。"
                    ),
                })

            if not mc.get("unmeasured") and _bar_ancs_sp:
                _sp_fc = max(5.0, float(getattr(job, "sp", 10.0) or 10.0))
                _ts_fc = str(mc.get("time_sig") or "").strip()
                _pt_fc = _parse_meter_fraction(_ts_fc) if _ts_fc else None
                _bq_fc = float(_pt_fc[2]) if _pt_fc else None
                _bar_ancs_fc_norm = _normalize_polyphonic_bar_anchors(
                    gm,
                    list(_bar_ancs_sp),
                    bar_q=_bq_fc,
                    is_unmeasured=False,
                    staves_matched=(u4a.get("staves_matched") or []) if isinstance(u4a, dict) else None,
                )
                _anc_by_st_fc: dict[int, list[dict[str, Any]]] = {}
                for _a_fc in _bar_ancs_fc_norm:
                    if _a_fc.get("kind") == "note" and not _a_fc.get("grace"):
                        _anc_by_st_fc.setdefault(int(_a_fc.get("staff") or 1), []).append(_a_fc)
                for _st_k_fc in _anc_by_st_fc:
                    _anc_by_st_fc[_st_k_fc].sort(key=lambda x: (float(x.get("cx_clean") or 0.0), -float(x.get("cy_clean") or 0.0)))

                def _diat_key_fc(p_str: Any) -> tuple[str, int] | None:
                    _m_fc = re.fullmatch(r"([A-Ga-g])[#b]*(-?\d+)", str(p_str or "").strip())
                    return (_m_fc.group(1).upper(), int(_m_fc.group(2))) if _m_fc else None

                for _v_fc in (mc.get("voices") or []):
                    if not isinstance(_v_fc, dict):
                        continue
                    _def_st_fc = int(_v_fc.get("default_staff") or 1)
                    _vid_fc = int(_v_fc.get("voice") or 1)
                    _cursors_fc: dict[int, int] = {}
                    _prev_root_fc: dict[int, tuple[dict[str, Any] | None, str]] = {}
                    _fake_hits_fc: list[tuple[str, str, float]] = []
                    for _ev_fc in (_v_fc.get("events") or []):
                        if not isinstance(_ev_fc, dict) or _ev_fc.get("kind") != "note" or _ev_fc.get("grace"):
                            if isinstance(_ev_fc, dict) and _ev_fc.get("kind") == "rest":
                                _prev_root_fc.pop(int(_ev_fc.get("staff") or _def_st_fc), None)
                            continue
                        _st_e_fc = int(_ev_fc.get("staff") or _def_st_fc)
                        _dk_e_fc = _diat_key_fc(_ev_fc.get("pitch"))
                        _pool_fc = _anc_by_st_fc.get(_st_e_fc) or []
                        _matched_a_fc: dict[str, Any] | None = None
                        if _dk_e_fc and _pool_fc:
                            _cur_i = _cursors_fc.get(_st_e_fc, 0)
                            for _j_fc in range(_cur_i, min(len(_pool_fc), _cur_i + 6)):
                                if _diat_key_fc(_pool_fc[_j_fc].get("pitch_draft")) == _dk_e_fc:
                                    _matched_a_fc = _pool_fc[_j_fc]
                                    _cursors_fc[_st_e_fc] = _j_fc + 1
                                    break
                        if _ev_fc.get("chord"):
                            _pr_a, _pr_p = _prev_root_fc.get(_st_e_fc, (None, ""))
                            if (
                                _pr_a is not None
                                and _matched_a_fc is not None
                                and _matched_a_fc is not _pr_a
                                and not _matched_a_fc.get("chord")
                            ):
                                _cx_root = float(_pr_a.get("cx_clean") or 0.0)
                                _cx_cur = float(_matched_a_fc.get("cx_clean") or 0.0)
                                _dx_sp = abs(_cx_cur - _cx_root) / _sp_fc
                                if _dx_sp >= 1.8:
                                    _near_same = any(
                                        _a_near is not _pr_a
                                        and _diat_key_fc(_a_near.get("pitch_draft")) == _dk_e_fc
                                        and abs(float(_a_near.get("cx_clean") or 0.0) - _cx_root) <= 1.1 * _sp_fc
                                        for _a_near in _pool_fc
                                    )
                                    if not _near_same:
                                        _fake_hits_fc.append((_pr_p, str(_ev_fc.get("pitch") or "?"), _dx_sp))
                        else:
                            _prev_root_fc[_st_e_fc] = (_matched_a_fc, str(_ev_fc.get("pitch") or "?"))
                    if len(_fake_hits_fc) >= 2 or (len(_fake_hits_fc) == 1 and _fake_hits_fc[0][2] >= 3.0):
                        _ex_s = "、".join(f"{a}→{b}(距{d:.1f}sp)" for a, b, d in _fake_hits_fc[:3])
                        mark_omission_alerts.append({
                            "global_m": gm,
                            "category": "fake_chord_cheat_hard",
                            "message": (
                                f"M{gm} S{_def_st_fc} v{_vid_fc}: 检测到将水平明显分开的先后独立单音强行标为 \"chord\":true 抵消超拍（{_ex_s}）；"
                                f"严禁用假和弦凑拍，请取消这些 chord:true 并对照微距图核实每拍真实符杠层数与 3/6 连音（tuplet）后重存！"
                            ),
                        })

                # Reverse guard: split_real_chord_hard — block shattering vertical Copista chord clusters
                # (|dx| <= 0.45*sp on the same stem!) into sequential non-chord notes!
                for _v_sc in (mc.get("voices") or []):
                    if not isinstance(_v_sc, dict):
                        continue
                    _def_st_sc = int(_v_sc.get("default_staff") or 1)
                    _vid_sc = int(_v_sc.get("voice") or 1)
                    _pool_sc = _anc_by_st_fc.get(_def_st_sc) or []
                    if len(_pool_sc) < 2:
                        continue
                    _cur_sc = 0
                    _prev_m_sc: tuple[dict[str, Any] | None, str] = (None, "")
                    _split_hits_sc: list[tuple[str, str, float]] = []
                    for _ev_sc in (_v_sc.get("events") or []):
                        if not isinstance(_ev_sc, dict) or _ev_sc.get("kind") != "note" or _ev_sc.get("grace"):
                            if isinstance(_ev_sc, dict) and _ev_sc.get("kind") == "rest":
                                _prev_m_sc = (None, "")
                            continue
                        if int(_ev_sc.get("staff") or _def_st_sc) != _def_st_sc:
                            continue
                        _dk_sc = _diat_key_fc(_ev_sc.get("pitch"))
                        _m_a_sc: dict[str, Any] | None = None
                        if _dk_sc:
                            for _j_sc in range(_cur_sc, min(len(_pool_sc), _cur_sc + 5)):
                                if _diat_key_fc(_pool_sc[_j_sc].get("pitch_draft")) == _dk_sc:
                                    _m_a_sc = _pool_sc[_j_sc]
                                    _cur_sc = _j_sc + 1
                                    break
                        if not _ev_sc.get("chord"):
                            _pa_sc, _pp_sc = _prev_m_sc
                            if (
                                _pa_sc is not None
                                and _m_a_sc is not None
                                and _m_a_sc is not _pa_sc
                                and (_m_a_sc.get("chord") or _pa_sc.get("chord"))
                                and int(_m_a_sc.get("voice") or 1) == int(_pa_sc.get("voice") or 1)
                            ):
                                _dx_sc = abs(float(_m_a_sc.get("cx_clean") or 0.0) - float(_pa_sc.get("cx_clean") or 0.0)) / _sp_fc
                                if _dx_sc <= 0.45:
                                    _split_hits_sc.append((_pp_sc, str(_ev_sc.get("pitch") or "?"), _dx_sc))
                            _prev_m_sc = (_m_a_sc, str(_ev_sc.get("pitch") or "?"))
                    if len(_split_hits_sc) >= 2:
                        _ex_sc = "、".join(f"{a}+{b}(距{d:.2f}sp)" for a, b, d in _split_hits_sc[:3])
                        mark_omission_alerts.append({
                            "global_m": gm,
                            "category": "split_real_chord_hard",
                            "message": (
                                f"M{gm} S{_def_st_sc} v{_vid_sc}: 检测到把底稿中垂直叠在一起的真和弦（{_ex_sc}）拆成了先后发声的单音！"
                                f"请保留这些和弦的 \"chord\":true 与原印刷时值（勿拆散真和弦再改成 16/32 分凑拍）后重存！"
                            ),
                        })

                # Universal cross-staff vertical time-sync guard (cross_staff_desync_hard):
                # Notes vertically aligned on the printed page (|cx_s1 - cx_s2| <= 0.85*sp) MUST share the same beat time!
                if int(job.n_staves or 1) >= 2:
                    _all_ancs_sync = all_staff_anchors_by_gm.get(gm) or []
                    _anc_st_sync: dict[int, list[dict[str, Any]]] = {}
                    for _as in _all_ancs_sync:
                        if _as.get("kind") == "note" and not _as.get("grace"):
                            _anc_st_sync.setdefault(int(_as.get("staff") or 1), []).append(_as)
                    for _sk_s in _anc_st_sync:
                        _anc_st_sync[_sk_s].sort(key=lambda x: (float(x.get("cx_clean") or 0.0), -float(x.get("cy_clean") or 0.0)))

                    # Collect primary submitted voices per staff from current measure + saved sibling focus_staff windows
                    _voices_by_st_sync: dict[int, list[dict[str, Any]]] = {}
                    for _vs in (mc.get("voices") or []):
                        if isinstance(_vs, dict) and (_vs.get("events") or []):
                            _voices_by_st_sync.setdefault(int(_vs.get("default_staff") or 1), []).append(_vs)
                    if focus_staff_win is not None and win_out_dir.is_dir():
                        for _sib_fp in sorted(win_out_dir.glob(f"{unit_key}__*.json")):
                            if _sib_fp.name == _win_fname(unit_key, window_file):
                                continue
                            try:
                                _sib_d = json.loads(_sib_fp.read_text(encoding="utf-8"))
                            except Exception:
                                continue
                            _sib_fs = _sib_d.get("focus_staff")
                            if _sib_fs is None or int(_sib_fs) == focus_staff_win:
                                continue
                            for _sib_m in (_sib_d.get("measures") or []):
                                if isinstance(_sib_m, dict) and int(_sib_m.get("global_m") or 0) == gm:
                                    for _sv_s in (_sib_m.get("voices") or []):
                                        if isinstance(_sv_s, dict) and (_sv_s.get("events") or []):
                                            _voices_by_st_sync.setdefault(int(_sib_fs), []).append(_sv_s)

                    def _voice_timeline_sync(v_obj: dict[str, Any], st_n: int) -> list[tuple[float, float, str]]:
                        pool_t = [a for a in (_anc_st_sync.get(st_n) or []) if not a.get("chord")]
                        cur_t = 0
                        beat_t = 0.0
                        pts: list[tuple[float, float, str]] = []
                        for ev_t in (v_obj.get("events") or []):
                            if not isinstance(ev_t, dict) or ev_t.get("grace") or ev_t.get("chord"):
                                continue
                            if ev_t.get("kind") == "note":
                                dk_t = _diat_key_fc(ev_t.get("pitch"))
                                if dk_t and pool_t:
                                    for jj in range(cur_t, min(len(pool_t), cur_t + 6)):
                                        if _diat_key_fc(pool_t[jj].get("pitch_draft")) == dk_t:
                                            pts.append((beat_t, float(pool_t[jj].get("cx_clean") or 0.0), str(ev_t.get("pitch") or "?")))
                                            cur_t = jj + 1
                                            break
                            dq_v = _DUR_Q_MAP.get(str(ev_t.get("type") or "quarter").lower(), 1.0)
                            dt_v = int(ev_t.get("dots") or 0)
                            if dt_v == 1:
                                dq_v *= 1.5
                            elif dt_v == 2:
                                dq_v *= 1.75
                            tp_v = ev_t.get("tuplet")
                            if isinstance(tp_v, dict) and tp_v.get("actual") and tp_v.get("normal"):
                                dq_v *= float(tp_v["normal"]) / float(tp_v["actual"])
                            beat_t += dq_v
                        return pts

                    if 1 in _voices_by_st_sync and 2 in _voices_by_st_sync:
                        _v1_s = max(_voices_by_st_sync[1], key=lambda v: len(v.get("events") or []))
                        _v2_s = max(_voices_by_st_sync[2], key=lambda v: len(v.get("events") or []))
                        _tl1 = _voice_timeline_sync(_v1_s, 1)
                        _tl2 = _voice_timeline_sync(_v2_s, 2)
                        if len(_tl1) >= 4 and len(_tl2) >= 4:
                            _desyncs: list[tuple[float, float, str, str]] = []
                            for t2, cx2, p2 in _tl2:
                                if t2 <= 0.05:
                                    continue
                                near1 = [x for x in _tl1 if abs(x[1] - cx2) <= 0.85 * _sp_fc]
                                if not near1:
                                    continue
                                best1 = min(near1, key=lambda x: abs(x[1] - cx2))
                                if abs(best1[0] - t2) >= 0.25:
                                    _desyncs.append((best1[0], t2, best1[2], p2))
                            if len(_desyncs) >= 2 or (len(_desyncs) == 1 and abs(_desyncs[0][0] - _desyncs[0][1]) >= 0.45):
                                _ds_ex = "、".join(f"S1 {p1}(第{t1+1:.2g}拍) 与 S2 {p2}(你算到第{t2+1:.2g}拍)" for t1, t2, p1, p2 in _desyncs[:3])
                                mark_omission_alerts.append({
                                    "global_m": gm,
                                    "category": "cross_staff_desync_hard",
                                    "message": (
                                        f"M{gm}: 检测到左右手纵坐标严重错拍——原谱垂直对齐在同一条纵线上的音时间点对不上（{_ds_ex}）！"
                                        f"请对照高清分段图上的青色拍线与【跨谱表纵坐标逐拍对齐参考】，核查前几拍是否漏写 6:4 六连音 / 3:2 三连音或改错了时值，修正后重存！"
                                    ),
                                })

            if err > 0.20 and not mc.get("unmeasured"):
                _sub_anc_cnt = sum(
                    1 for _a_b in _bar_ancs_sp
                    if _a_b.get("kind") == "note" and not _a_b.get("chord") and not _a_b.get("grace")
                    and str(_a_b.get("type_draft") or "").lower() in ("eighth", "16th", "32nd", "64th")
                )
                if _sub_anc_cnt >= 4:
                    specialist_requests_by_gm.setdefault(gm, []).append({
                        "kind": "beam_count",
                        "staff": None,
                    })

            # Anti-cheat Guard A: Block hallucinated unprinted irregular tuplets (e.g. 5:4 / 7:4) when
            # Copista detected ZERO tuplet numerals in this bar (det_tuplet_count == 0) and no prior simile tuplet!
            # Stops models from erasing 3-beam 32nd notes into 16th + fake 5:4 quintuplets to cheat 20 notes into 4/4.
            _d4a_tu = density_by_gm.get(gm) or {}
            _det_tup_n = int(_d4a_tu.get("det_tuplet_count") or 0)
            _prev_tup_ref = prev_tuplet_scan
            if _prev_tup_ref is None and isinstance(entry_state_dict.get("recent_tuplet"), dict):
                _rt_e = entry_state_dict["recent_tuplet"]
                if int(_rt_e.get("actual") or 0) >= 2 and int(_rt_e.get("normal") or 0) >= 1:
                    _prev_tup_ref = (int(_rt_e["actual"]), int(_rt_e["normal"]))
            if _det_tup_n == 0 and not mc.get("unmeasured"):
                for _vv_tu in (mc.get("voices") or []):
                    if not isinstance(_vv_tu, dict):
                        continue
                    _vc_tu = int(_vv_tu.get("voice") or 1)
                    _st_tu = int(_vv_tu.get("default_staff") or (2 if _vc_tu >= 5 else 1))
                    _evs_tu = [e for e in (_vv_tu.get("events") or []) if isinstance(e, dict) and e.get("kind") == "note" and not e.get("chord") and not e.get("grace")]
                    _tu_ratios: dict[tuple[int, int], int] = {}
                    for _et in _evs_tu:
                        _tp = _et.get("tuplet")
                        if isinstance(_tp, dict):
                            _ta = int(_tp.get("actual") or 0)
                            _tn = int(_tp.get("normal") or 0)
                            if _ta >= 2 and _tn >= 1 and _ta != _tn:
                                _tu_ratios[(_ta, _tn)] = _tu_ratios.get((_ta, _tn), 0) + 1
                    if not _tu_ratios:
                        continue
                    _n32_4a = sum(
                        1 for _a32 in _bar_ancs_sp
                        if _a32.get("kind") == "note" and not _a32.get("chord") and not _a32.get("grace")
                        and int(_a32.get("staff") or 1) == _st_tu
                        and str(_a32.get("type_draft") or "").lower() in ("32nd", "64th")
                    )
                    _n32_saved = sum(1 for _et in _evs_tu if str(_et.get("type") or "").lower() in ("32nd", "64th"))
                    for (_ta, _tn), _tc in _tu_ratios.items():
                        if _prev_tup_ref == (_ta, _tn):
                            continue
                        _is_irreg_odd = _ta in (5, 7, 9, 10, 11) and _tc >= _ta
                        _erased_32nds = (_n32_4a >= 4 and _n32_saved == 0 and _tc >= _ta)
                        if _is_irreg_odd or _erased_32nds:
                            mark_omission_alerts.append({
                                "global_m": gm,
                                "category": "hallucinated_unprinted_tuplet_hard",
                                "message": (
                                    f"M{gm} v{_vc_tu}: 原谱本小节未检出任何连音数字(det_tuplet_count=0)，且底稿已检出 {_n32_4a} 颗三十二分音符(3杠)，"
                                    f"严禁把三杠 32nd 抹成 16th 再凭空捏造 {_ta}:{_tn} 连音凑拍！"
                                    "请按图实数哪些是双杠 16th、哪些是三杠 32nd（如 6×16th+4×32nd=2拍），删掉虚假 tuplet 后重存！"
                                ),
                            })
                            break

            # Anti-cheat Guard B: Block grand-staff LH voice (default_staff=2 / voice>=5) having ALL its notes
            # flipped onto staff=1 while Step 4a detected >=3 real LH notes on staff=2!
            if job.is_grand:
                _s2_4a_cnt = sum(
                    1 for _a2 in _bar_ancs_sp
                    if _a2.get("kind") == "note" and not _a2.get("grace") and int(_a2.get("staff") or 1) == 2
                )
                if _s2_4a_cnt >= 3:
                    for _vv_lh in (mc.get("voices") or []):
                        if not isinstance(_vv_lh, dict):
                            continue
                        _vc_lh = int(_vv_lh.get("voice") or 1)
                        _def_lh = int(_vv_lh.get("default_staff") or (2 if _vc_lh >= 5 else 1))
                        if _def_lh != 2 and _vc_lh < 5:
                            continue
                        _lh_notes = [
                            e for e in (_vv_lh.get("events") or [])
                            if isinstance(e, dict) and e.get("kind") == "note" and not e.get("grace")
                        ]
                        if len(_lh_notes) >= 2 and all(int(e.get("staff") or _def_lh) == 1 for e in _lh_notes):
                            pending_lh_staff_restores.append(_vv_lh)
                            mark_omission_alerts.append({
                                "global_m": gm,
                                "category": "lh_voice_all_notes_on_staff1_hard",
                                "message": (
                                    f"M{gm} v{_vc_lh}(default_staff=2): 左手声部全部 {len(_lh_notes)} 颗音符被写成了 staff:1，"
                                    "导致左手谱表变空、低音串进高音谱表！请将左手音符的 staff 改回 2（仅真正跨谱表的极少数音用 staff:1）后重存！"
                                ),
                            })

    if active_profile == "workbuddy" and prev_tuplet_scan is not None and "recent_tuplet" not in exit_state_dict:
        exit_state_dict["recent_tuplet"] = {"actual": prev_tuplet_scan[0], "normal": prev_tuplet_scan[1]}
    if active_profile == "workbuddy" and prev_beamed_tremolo_scan >= 1 and "recent_beamed_tremolo" not in exit_state_dict:
        exit_state_dict["recent_beamed_tremolo"] = prev_beamed_tremolo_scan

    for st_open, (open_gm, stype_open, sz_open) in sorted(win_open_oct.items()):
        if not _state_mentions_octave_shift(exit_state_dict, st_open):
            unclosed_octave_shifts.append({
                "staff": st_open,
                "opened_at_m": open_gm,
                "shift_type": stype_open,
                "size": sz_open,
            })
            octave_shift_checks.append(
                f"UNCLOSED octave_shift on staff {st_open} (opened '{stype_open}' at M{open_gm}, never closed before window end): "
                "check zoom_clean_path whether the 8va/8vb dashed hook ended inside this window and add shift_type='stop' — "
                "otherwise later bars may shift by an octave! If 8va/8vb genuinely continues into the next window, set "
                f"exit_state.octave_shift={{'staff':{st_open},'shift_type':'{stype_open}'}}."
            )

    # Anti-cheat Guard C: Cross-window inherited octave_shift stop check!
    # If the immediately preceding saved window left an 8va/8vb open in exit_state.octave_shift AND this window's
    # exit_state closed it (None / omitted) WITHOUT emitting any shift_type='stop' inside this window,
    # the compiler would be forced to auto-close at the very end of the bar, shifting all post-hook notes by an octave!
    _win_closed_oct_staves: set[int] = set()
    for _mc_oc in out_ms:
        for _st_oc, _st_tp, _sz_oc in _iter_measure_octave_shifts(_mc_oc):
            if _st_tp == "stop":
                _win_closed_oct_staves.add(int(_st_oc))
    _min_gm_win = min(expected_gms) if expected_gms else 0
    if _min_gm_win > 1 and win_out_dir.is_dir():
        _prev_open_oct_by_st: dict[int, str] = {}
        try:
            for _pw in win_out_dir.glob("*.json"):
                _pd = json.loads(_pw.read_text(encoding="utf-8"))
                if int(_pd.get("global_m_end") or 0) != _min_gm_win - 1:
                    continue
                if str(_pd.get("run_dir_name") or "") not in ("", run_dir.name):
                    continue
                _p_ex = _pd.get("exit_state") or {}
                _p_os = _p_ex.get("octave_shift") if isinstance(_p_ex, dict) else None
                _os_items = _p_os if isinstance(_p_os, list) else ([_p_os] if isinstance(_p_os, dict) else [])
                for _oi in _os_items:
                    if isinstance(_oi, dict):
                        _ost = str(_oi.get("shift_type") or "").strip().lower()
                        if _ost in ("down", "up"):
                            _prev_open_oct_by_st[int(_oi.get("staff") or 1)] = _ost
                if _prev_open_oct_by_st:
                    break
        except Exception:
            _prev_open_oct_by_st = {}
        for _inh_st, _inh_type in sorted(_prev_open_oct_by_st.items()):
            if not _state_mentions_octave_shift(exit_state_dict, _inh_st) and _inh_st not in _win_closed_oct_staves:
                _lbl_8 = "8va(down)" if _inh_type == "down" else "8vb(up)"
                mark_omission_alerts.append({
                    "global_m": _min_gm_win,
                    "category": "missing_inherited_octave_stop_hard",
                    "message": (
                        f"M{_min_gm_win} S{_inh_st}: 上一窗末尾仍有未闭合的高/低八度线 {_lbl_8}，本窗 exit_state 已将其归零，"
                        f"但本窗事件中未写入任何 shift_type:'stop'！编译器被迫拖到本小节最末尾闭合，会把虚线折钩之后的音符集体错移八度！"
                        f"请看图在虚线折钩结束的那颗音符后补写 directions_after:[{{\"type\":\"octave_shift\",\"shift_type\":\"stop\",\"size\":8,\"staff\":{_inh_st}}}] 后重存！"
                    ),
                })

    missing_measures = [gm for gm in expected_gms if gm not in seen_gms]
    extra_measures = [gm for gm in sorted(seen_gms) if gm not in expected_gm_set]

    wb_hard_omissions = [
        _oa for _oa in mark_omission_alerts
        if active_profile == "workbuddy"
        and isinstance(_oa, dict)
        and str(_oa.get("category") or "") in (
            "note_count_drop",
            "diatonic_pitch_drift",
            "duration_family_drift",
            "dropped_mid_bar_clef_hard",
            "fake_chord_cheat_hard",
            "split_real_chord_hard",
            "cross_staff_desync_hard",
            "grand_staff_lh_bogus_8va_hard",
            "grand_staff_lh_bogus_8vb_hard",
            "hallucinated_unprinted_tuplet_hard",
            "lh_voice_all_notes_on_staff1_hard",
            "missing_inherited_octave_stop_hard",
        )
    ]
    from app.step4_omr.agent_quality import rhythm, same_draft
    # Persist real prior/locked changes so the stitcher sees exactly what save checked.
    for m in out_ms:
        gm = int(m["global_m"])
        start = bar_in_sys_by_gm.get(gm)
        prior = locked_meter_map.get(gm) or prior_ts_by_bar.get(start)
        if gm == min(expected_gms, default=0) and not prior and not entry_state_dict.get("time_sig"):
            earlier = [i for i in prior_ts_by_bar if i <= (start or 1)]
            prior = prior_ts_by_bar[max(earlier)] if earlier else None
        if not m.get("time_sig") and not m.get("unmeasured") and prior and prior != "unmeasured":
            m["time_sig"] = prior
    try:
        checked = rhythm(out_ms, entry_state_dict)
    except (ValueError, TypeError, KeyError, ZeroDivisionError):
        return dict(ok=False, needs_fix=True, error="INVALID_DURATION", next_action="Check the meter, note values, dots and tuplet ratios.")
    missing_ts = [b["m"] for b in checked if b["issue"] == "unknown_meter" and (b["sounding"] or b["actual"])]
    if any(b["issue"] == "possible_merged_bars" for b in checked):
        meter_issues.append(dict(measures=[b["m"] for b in checked if b["issue"]=="possible_merged_bars"],
                                 message="Possible merged bars. Compare the grid to the original before adjusting durations."))
    if missing_ts:
        meter_issues.append(dict(measures=missing_ts, message="Check the printed meter and changes. Set time_sig on the first bar of each window and every change. Never guess 4/4."))
    draft_matches = same_draft(out_ms, anchors_by_gm)
    needs_fix_flag = bool(
        issues
        or missing_measures
        or extra_measures
        or band_issues
        or schema_issues
        or missing_staff_issues
        or lazy_rest_issues
        or meter_issues
        or wb_hard_omissions
    )
    issue_summary = {
        "beat_issues": len(issues),
        "missing_measures": len(missing_measures),
        "extra_measures": len(extra_measures),
        "band_issues": len(band_issues),
        "schema_issues": len(schema_issues),
        "missing_staff_issues": len(missing_staff_issues),
        "lazy_rest_issues": len(lazy_rest_issues),
        "meter_issues": len(meter_issues),
        "note_drop_or_double_accid": len(wb_hard_omissions),
    }

    tier, _ = _classify_unit(job, u4a)
    win_out_dir.mkdir(parents=True, exist_ok=True)
    out_p = win_out_dir / _win_fname(unit_key, window_file)
    prev_attempt = 0
    prev_rescue_granted = False
    prev_rescue_used = False
    if out_p.is_file():
        try:
            prev_doc = json.loads(out_p.read_text(encoding="utf-8"))
            if prev_doc.get("layout_run_id") and prev_doc["layout_run_id"] != job.layout_run_id:
                prev_doc = {"save_attempt": 0}
            prev_attempt = int(prev_doc.get("save_attempt", 1))
            prev_rescue_granted = bool(prev_doc.get("review_rescue_granted"))
            prev_rescue_used = bool(prev_doc.get("review_rescue_used"))
        except Exception:
            prev_attempt = 1
    save_attempt = prev_attempt + 1
    is_review_rescue_save = bool(prev_rescue_granted and not prev_rescue_used)

    # Final-attempt safety net: if the model exhausted its 3 retries and STILL dropped a Step 4a verified
    # mid-bar clef (mathematically proven to rescue >=2 extreme ledger-line notes back inside the staff),
    # automatically restore `clef_before` onto the exact anchor note before persisting the finalized window!
    if save_attempt >= 3 and pending_midbar_clef_restores:
        for _evs_res, _first_ev_idx, _cl_res, _bef_p_res in pending_midbar_clef_restores:
            if not isinstance(_evs_res, list) or not _cl_res:
                continue
            # Check if clef_before was somehow already added
            if any(isinstance(e, dict) and str(e.get("clef_before") or "").strip() == _cl_res for e in _evs_res):
                continue
            _target_i = _first_ev_idx
            if _bef_p_res:
                # Prefer the exact note matching Step 4a's before_anchor pitch just before _first_ev_idx
                for _bk in range(max(0, _first_ev_idx - 4), min(len(_evs_res), _first_ev_idx + 1)):
                    _ev_bk = _evs_res[_bk]
                    if (
                        isinstance(_ev_bk, dict)
                        and _ev_bk.get("kind") == "note"
                        and not _ev_bk.get("chord")
                        and str(_ev_bk.get("pitch") or "").strip().upper() == _bef_p_res.upper()
                    ):
                        _target_i = _bk
                        break
            if 0 <= _target_i < len(_evs_res) and isinstance(_evs_res[_target_i], dict):
                _evs_res[_target_i]["clef_before"] = _cl_res

    if save_attempt >= 3 and pending_lh_staff_restores:
        for _vv_res in pending_lh_staff_restores:
            for _ev_r in (_vv_res.get("events") or []):
                if isinstance(_ev_r, dict) and _ev_r.get("kind") == "note":
                    _ev_r["staff"] = 2

    if save_attempt >= 3 and pending_bogus_8vb_strips:
        for _mc_bs, _st_bs in pending_bogus_8vb_strips:
            def _keep_non_bogus_oct(d_list: list[Any], st_target: int) -> list[Any]:
                out_dl: list[Any] = []
                for _d in (d_list or []):
                    if (
                        isinstance(_d, dict)
                        and str(_d.get("type") or "").lower() in ("octave_shift", "octave-shift")
                        and int(_d.get("staff") or 1) == st_target
                        and str(_d.get("shift_type") or "").strip().lower() in ("up", "stop")
                    ):
                        continue
                    out_dl.append(_d)
                return out_dl
            for _dk_bs in ("header_directions", "directions"):
                if isinstance(_mc_bs.get(_dk_bs), list):
                    _mc_bs[_dk_bs] = _keep_non_bogus_oct(_mc_bs[_dk_bs], _st_bs)
            for _vo_bs in (_mc_bs.get("voices") or []):
                if not isinstance(_vo_bs, dict):
                    continue
                for _ev_bs in (_vo_bs.get("events") or []):
                    if not isinstance(_ev_bs, dict):
                        continue
                    for _dk_bs in ("directions_before", "directions_after", "directions"):
                        if isinstance(_ev_bs.get(_dk_bs), list):
                            _ev_bs[_dk_bs] = _keep_non_bogus_oct(_ev_bs[_dk_bs], _st_bs)

    wc = {
        "unit_key": unit_key,
        "window_file": window_file,
        "layout_run_id": job.layout_run_id,
        "run_dir_name": run_dir.name,
        "global_m_start": int(win_meta.get("global_m_start") or 0),
        "global_m_end": int(win_meta.get("global_m_end") or 0),
        "dual_image": True,
        "tier": tier,
        "enable_thinking": True,
        "entry_state": entry_state_dict,
        "exit_state": exit_state_dict,
        "measures": out_ms,
        "model": agent_label,
        "trust_mode": "vlm_first",
        "truncated": False,
        "reasoning": "",
        "reasoning_tokens": 0,
        "usage": {},
        "elapsed_sec": 0.0,
        "save_attempt": save_attempt,
        "save_needs_fix": needs_fix_flag,
        "draft_matches": draft_matches,
        "mark_omission_alerts": mark_omission_alerts[:12],
        "save_issue_summary": issue_summary,
        "unclosed_octave_shifts": unclosed_octave_shifts,
        "review_rescue_granted": prev_rescue_granted,
        "review_rescue_used": bool(prev_rescue_used or is_review_rescue_save),
    }
    if focus_staff_win is not None:
        wc["focus_staff"] = focus_staff_win
    atomic_write_json(out_p, wc)
    resp_out: dict[str, Any] = {
        "ok": True,
        "unit_key": unit_key,
        "window_file": window_file,
        "measures_saved": len(out_ms),
        "beat_exact": sum(not b["issue"] for b in checked),
        "rhythm_review": [b for b in checked if b["issue"]],
        "draft_review": "Draft identical. Recheck pitches, tuplets, key changes, accidentals and marks on the clean image. Keep correct notes." if draft_matches else "",
        "beat_issues": issues,
        "missing_measures": missing_measures,
        "extra_measures": extra_measures,
        "band_issues": band_issues[:12],
        "schema_issues": schema_issues[:12],
        "missing_staff_issues": missing_staff_issues[:8],
        "lazy_rest_issues": lazy_rest_issues[:8],
        "meter_issues": meter_issues[:8],
        "save_attempt": save_attempt,
        "needs_fix": needs_fix_flag,
        "saved": str(out_p),
    }
    if octave_shift_checks:
        resp_out["octave_shift_check"] = octave_shift_checks[:8]
    if unclosed_octave_shifts:
        resp_out["unclosed_octave_shifts"] = unclosed_octave_shifts
    if meter_change_checks:
        resp_out["meter_change_check"] = meter_change_checks[:8]
    if tremolo_checks:
        resp_out["tremolo_check"] = tremolo_checks[:8]
    if is_precision_profile:
        resp_out["echo_summary"] = [_format_measure_echo(mc) for mc in out_ms]
    if active_profile == "workbuddy":
        _omit_retry_cats = {
            "slurs_ties",
            "slur_instead_of_tie",
            "arpeggiate",
            "dynamics_missing",
            "dynamics_wedges_expr",
            "articulations",
            "fermata",
            "mid_bar_clef",
            "lyrics",
            "note_count_drop",
            "diatonic_pitch_drift",
            "duration_family_drift",
            "accidentals",
            "double_accidentals",
            "grace_notes",
            "implicit_tuplet_or_tremolo",
            "beamed_tremolo_simile",
            "trill_vs_tremolo",
            "rest_duration_drift",
            "tremolo_dropped_after_halving",
            "extreme_ledger_clef_or_8va",
            "dropped_mid_bar_clef_hard",
            "fake_chord_cheat_hard",
            "split_real_chord_hard",
            "cross_staff_desync_hard",
            "grand_staff_lh_bogus_8va_hard",
            "grand_staff_lh_bogus_8vb_hard",
            "hallucinated_unprinted_tuplet_hard",
            "lh_voice_all_notes_on_staff1_hard",
            "missing_inherited_octave_stop_hard",
        }
        _high_omissions = []
        for _oa in mark_omission_alerts:
            if not isinstance(_oa, dict):
                continue
            _cat = str(_oa.get("category") or "")
            if _cat not in _omit_retry_cats:
                continue
            if _cat == "slurs_ties":
                _gm_o = int(_oa.get("global_m") or 0)
                if int((density_by_gm.get(_gm_o) or {}).get("det_curve_count") or 0) < 2:
                    continue
            _high_omissions.append(_oa)
        if not needs_fix_flag and (save_attempt >= 2 or not _high_omissions):
            resp_out["stop_retrying"] = True
            resp_out["next_action"] = (
                "OK：本窗校验通过，立刻进入下一个未完成窗口"
                + ("（残余软提示将在第 4 步高清拼板统一核对，无需本窗重存）。" if mark_omission_alerts else "。")
            )
        elif not needs_fix_flag and _high_omissions and save_attempt < 2:
            resp_out["stop_retrying"] = False
            resp_out["omission_retry_recommended"] = True
            _omit_c_cats = {
                "rest_duration_drift",
                "implicit_tuplet_or_tremolo",
                "duration_family_drift",
                "extreme_ledger_clef_or_8va",
                "accidentals",
                "double_accidentals",
            }
            _omit_gms = sorted({
                int(_oa["global_m"])
                for _oa in _high_omissions
                if isinstance(_oa, dict)
                and _oa.get("global_m") is not None
                and str(_oa.get("category") or "") in _omit_c_cats
                and int(_oa["global_m"]) in expected_gm_set
            })
            if _omit_gms and not (
                job.is_unpitched
                or bool(getattr(job, "is_tab_pair", False))
                or str(job.staff_type or "5-line").strip().lower() in ("drum-kit", "tab", "1-line")
            ):
                try:
                    from app.step4_omr.vision_crops import render_level_c_fix_views

                    _m_anc_o = {
                        int(m.get("global_m") or 0): list(m.get("anchors") or [])
                        for m in (u4a.get("measures") or [])
                        if m.get("global_m") is not None
                    }
                    _sav_o = {
                        int(m.get("global_m") or 0): m
                        for m in (out_ms or [])
                        if isinstance(m, dict) and m.get("global_m") is not None
                    }
                    _omit_macros = render_level_c_fix_views(
                        job.clean_path,
                        job.measure_boxes,
                        float(job.clean_bbox_px[0]),
                        float(job.clean_bbox_px[1]),
                        int(job.global_m_start),
                        u4a.get("staves_matched") or [],
                        _m_anc_o,
                        _sav_o,
                        run_dir / "step4_omr" / "workbuddy_macros",
                        failing_gms=_omit_gms,
                        attempt_num=int(save_attempt),
                        guard_categories={str(_oa.get("category") or "") for _oa in _high_omissions if isinstance(_oa, dict)},
                        unit_key=str(job.unit_key),
                    )
                    if _omit_macros:
                        resp_out["macro_views_for_fix"] = _omit_macros
                except Exception:
                    pass
            resp_out["next_action"] = (
                "节拍与音数已通过，但漏标雷达检测到本窗漏写了记号或疑似休止符/连音偏差（见 mark_omission_alerts）；"
                "请优先打开返回的 `macro_views_for_fix` C 档图（若顶部附带休止符对照卡请直接逐钩核对）或主图补齐并重存 1 次（第 2 次保存后强制推进下一窗）。"
            )
        elif save_attempt >= 3:
            resp_out["stop_retrying"] = True
            if is_review_rescue_save:
                resp_out["review_rescue_used"] = True
                resp_out["next_action"] = (
                    "OK：review-sheet 定向补救保存已完成，立刻推进下一步。"
                    if not needs_fix_flag
                    else "STOP_RETRY：review-sheet 补救额度已用完，立刻进入 spanner-prepare！"
                )
            else:
                resp_out["next_action"] = "STOP_RETRY：已达单窗硬修重试上限(3次)，严禁第4次重试，立刻进入下一个未完成窗口！"
        else:
            resp_out["stop_retrying"] = False
            # On-demand beam-safe macro escalation: generate/return micro-zoom plates for failing bars in this window
            failing_gms: list[int] = []
            for _it in issues:
                if isinstance(_it, dict) and _it.get("global_m") is not None:
                    failing_gms.append(int(_it["global_m"]))
            for _hoa in wb_hard_omissions:
                if _hoa.get("global_m") is not None:
                    failing_gms.append(int(_hoa["global_m"]))
            for _txt in (meter_issues + lazy_rest_issues + missing_staff_issues):
                for _m_hit in re.findall(r"\bM(\d+)\b", str(_txt)):
                    failing_gms.append(int(_m_hit))
            if not failing_gms:
                failing_gms = list(expected_gms)
            failing_gms = sorted({gm for gm in failing_gms if gm in expected_gm_set})
            fix_macros: list[dict[str, Any]] = []
            if failing_gms:
                try:
                    m_anc_u = {
                        int(m.get("global_m") or 0): list(m.get("anchors") or [])
                        for m in (u4a.get("measures") or [])
                        if m.get("global_m") is not None
                    }
                    m_den_u = {
                        int(m.get("global_m") or 0): (m.get("density") or {})
                        for m in (u4a.get("measures") or [])
                        if m.get("global_m") is not None
                    }
                    saved_by_m_cur = {
                        int(m.get("global_m") or 0): m
                        for m in (out_ms or [])
                        if isinstance(m, dict) and m.get("global_m") is not None
                    }
                    guard_cats_cur = {
                        str(_h.get("category") or "")
                        for _h in (wb_hard_omissions + mark_omission_alerts)
                        if isinstance(_h, dict) and _h.get("category")
                    }
                    # Prefer empirically calibrated Level C (sp ~= 38px) targeted beat crops
                    # (auto-attaching top rest reference card when suspect beat has a short rest,
                    # and falling back to 25%-overlap whole-bar C sweep when ambiguous or attempt >= 2).
                    if not (
                        job.is_unpitched
                        or bool(getattr(job, "is_tab_pair", False))
                        or str(job.staff_type or "5-line").strip().lower() in ("drum-kit", "tab", "1-line")
                    ):
                        from app.step4_omr.vision_crops import render_level_c_fix_views

                        fix_macros = render_level_c_fix_views(
                            job.clean_path,
                            job.measure_boxes,
                            float(job.clean_bbox_px[0]),
                            float(job.clean_bbox_px[1]),
                            int(job.global_m_start),
                            u4a.get("staves_matched") or [],
                            m_anc_u,
                            saved_by_m_cur,
                            run_dir / "step4_omr" / "workbuddy_macros",
                            failing_gms=failing_gms,
                            attempt_num=int(save_attempt),
                            guard_categories=guard_cats_cur,
                            unit_key=str(job.unit_key),
                        )
                    if not fix_macros:
                        gen_map = render_workbuddy_macro_views(
                            job,
                            u4a.get("staves_matched") or [],
                            m_anc_u,
                            m_den_u,
                            run_dir / "step4_omr" / "workbuddy_macros",
                            force_measures=failing_gms,
                        )
                        for gm_f in failing_gms:
                            fix_macros.extend(gen_map.get(gm_f) or [])
                except Exception:
                    fix_macros = []
            if wb_hard_omissions and not issues:
                _hard_msgs = " | ".join(str(_h.get("message") or "") for _h in wb_hard_omissions[:3])
                if fix_macros:
                    resp_out["macro_views_for_fix"] = fix_macros
                resp_out["next_action"] = (
                    f"HARD_FIX（拦截复核）：{_hard_msgs} "
                    "请立刻打开返回的 `macro_views_for_fix` C 档单拍高清图（sp≈38px；若顶部附带标准休止符对照卡请直接逐钩比对）修正并重存（严禁删音凑拍或编造未印连音；第 3 次保存后自动放行）。"
                )
            elif fix_macros:
                resp_out["macro_views_for_fix"] = fix_macros
                resp_out["next_action"] = (
                    "请打开本次返回的 `macro_views_for_fix` C 档高清复核图（sp≈38px；若顶部附带标准休止符对照卡请直接按钩数比对），"
                    "仅针对上述报错核对休止符/符杠层数/连音数字/声部/漏音并修正重存（最多 3 次保存，严禁删音凑拍）。"
                )
            else:
                resp_out["next_action"] = "请仅针对上述报错复看本窗图片修正并重存（最多 3 次保存，严禁删音凑拍）。"

        # Budgeted One-Shot Targeted Specialist 4x Zoom (Hard Anti-Loop Ledger: max 1/window, page cap, permanent fingerprint dedup)
        if specialist_requests_by_gm and save_attempt < 3 and not resp_out.get("stop_retrying"):
            ledger_p = _tasks_dir(run_dir) / "zoom_ledger.json"
            try:
                ledger = json.loads(ledger_p.read_text(encoding="utf-8")) if ledger_p.is_file() else {}
                if not isinstance(ledger, dict):
                    ledger = {}
            except Exception:
                ledger = {}
            seen_fps: set[str] = set(str(x) for x in (ledger.get("seen_fingerprints") or []))
            page_cnts: dict[str, int] = dict(ledger.get("page_counts") or {})
            win_cnts: dict[str, int] = dict(ledger.get("window_counts") or {})
            win_key_id = f"{unit_key}::{window_file}"
            pg_key_id = str(int(job.page_no))
            # Page budget: max(2, min(6, active_page_windows // 3 + 1))
            active_pg_wins = 6
            if mp_path.is_file():
                try:
                    _mf_l = json.loads(mp_path.read_text(encoding="utf-8"))
                    active_pg_wins = sum(
                        1 for _ww in (_mf_l.get("windows") or [])
                        if int(_ww.get("page_no") or 0) == int(job.page_no) and not _ww.get("auto_skipped")
                    ) or 6
                except Exception:
                    pass
            page_cap = max(2, min(6, (active_pg_wins // 3) + 1))

            if int(win_cnts.get(win_key_id) or 0) < 1 and int(page_cnts.get(pg_key_id) or 0) < page_cap:
                for gm_sp, reqs_sp in sorted(specialist_requests_by_gm.items()):
                    fresh_reqs: list[dict[str, Any]] = []
                    fresh_fps: list[str] = []
                    for r_sp in reqs_sp:
                        fp_sp = f"{unit_key}::M{gm_sp}::S{r_sp.get('staff')}::{r_sp.get('kind')}"
                        if fp_sp not in seen_fps:
                            fresh_reqs.append(r_sp)
                            fresh_fps.append(fp_sp)
                    if not fresh_reqs:
                        continue
                    try:
                        from app.step4_omr.copista_draft import render_workbuddy_specialist_zoom

                        spec_dir = run_dir / "step4_omr" / "workbuddy_macros"
                        spec_out_p = spec_dir / f"{unit_key}_m{gm_sp:03d}_specialist.jpg"
                        spec_res = render_workbuddy_specialist_zoom(
                            job,
                            u4a.get("staves_matched") or [],
                            gm_sp,
                            anchors_by_gm.get(gm_sp) or [],
                            fresh_reqs,
                            spec_out_p,
                        )
                    except Exception:
                        spec_res = None
                    if spec_res and spec_res.get("path"):
                        seen_fps.update(fresh_fps)
                        win_cnts[win_key_id] = int(win_cnts.get(win_key_id) or 0) + 1
                        page_cnts[pg_key_id] = int(page_cnts.get(pg_key_id) or 0) + 1
                        atomic_write_json(ledger_p, {
                            "seen_fingerprints": sorted(seen_fps),
                            "page_counts": page_cnts,
                            "window_counts": win_cnts,
                        })
                        resp_out["specialist_zoom_path"] = spec_res["path"]
                        resp_out["specialist_zoom_info"] = spec_res
                        _beam_hint_s = (
                            f"（本地杠厚参考：{'; '.join(spec_res['beam_clues'][:3])}）"
                            if spec_res.get("beam_clues")
                            else ""
                        )
                        resp_out["next_action"] = (
                            f"【专项 4× 高反差特写（本窗仅此 1 次）】请立刻打开 `{spec_res['path']}` 核对极端加线前是否漏谱号/8va 或数清每束横杠真实条数(1=8分/2=16分/3=32分/4=64分){_beam_hint_s}，修正后重存！ "
                            + str(resp_out.get("next_action") or "")
                        ).strip()
                        break
    if mark_omission_alerts or is_precision_profile:
        resp_out["mark_omission_alerts"] = mark_omission_alerts[:12]
    if "next_action" not in resp_out:
        if needs_fix_flag and save_attempt == 1:
            resp_out["next_action"] = "Inspect flagged measures and retry this window now."
        elif missing_measures:
            resp_out["next_action"] = "Repair missing measures before export. Continue other windows independently."
        else:
            resp_out["next_action"] = "Check any mark alerts visually, then continue with status --brief."
    return resp_out


def _build_all_rest_measures(job: Any) -> list[dict[str, Any]]:
    ts_by_bar = {int(t.get("bar_in_system") or 0): str(t.get("value") or "") for t in (job.time_signatures_prior or []) if t.get("value")}
    cur_ts = ts_by_bar.get(1)
    out = []
    for idx, gm in enumerate(range(job.global_m_start, job.global_m_end + 1), start=1):
        if idx in ts_by_bar:
            cur_ts = ts_by_bar[idx]
        voices = [
            {
                "voice": 1 if st.staff_local_idx == 1 else (st.staff_local_idx - 1) * 4 + 1,
                "default_staff": st.staff_local_idx,
                "events": [{"kind": "measure_rest", "staff": st.staff_local_idx}],
            }
            for st in job.staves
        ]
        out.append({
            "global_m": gm,
            "bar_in_system": idx,
            "time_sig": cur_ts,
            "attributes_changes": [],
            "header_directions": [],
            "voices": voices,
            "_is_overlap": False,
        })
    return out



def audit_musicxml_integrity(xml_path: Path) -> dict[str, Any]:
    """Quick post-compile sanity check on wedges, octave-shifts, ties, metronomes, and parts."""
    root = ET.fromstring(xml_path.read_text(encoding="utf-8"))
    unclosed_w, extra_w = [], []
    unclosed_o, extra_o = [], []
    unclosed_t, orphan_t = [], []
    unclosed_tr, extra_tr = [], []
    unclosed_mrep = []
    metronomes = []
    for part in root.findall("part"):
        pid = part.attrib.get("id", "?")
        ow, oo, ot, otr = {}, {}, {}, {}
        in_mrep = False
        for m in part.findall("measure"):
            mno = m.attrib.get("number", "?")
            for mr in m.findall(".//measure-style/measure-repeat"):
                mrt = str(mr.attrib.get("type") or "").strip().lower()
                if mrt == "start":
                    in_mrep = True
                elif mrt == "stop":
                    in_mrep = False
            if in_mrep and any((n.find("pitch") is not None or n.find("unpitched") is not None) for n in m.findall("note")):
                unclosed_mrep.append((pid, mno))
            for mt in m.findall(".//metronome"):
                metronomes.append((pid, mno, mt.findtext("beat-unit"), mt.findtext("per-minute")))
            for dir_el in m.findall("direction"):
                st_dir = dir_el.findtext("staff", "1")
                for w in dir_el.findall(".//wedge"):
                    wt, wn = w.attrib.get("type"), w.attrib.get("number", "1")
                    wkey = (st_dir, wn)
                    if wt in ("crescendo", "diminuendo"):
                        ow[wkey] = (mno, wt)
                    elif wt == "stop":
                        if wkey in ow:
                            del ow[wkey]
                        else:
                            extra_w.append((pid, mno, wkey))
                for o in dir_el.findall(".//octave-shift"):
                    ot_v, on = o.attrib.get("type"), o.attrib.get("number", "1")
                    okey = (st_dir, on)
                    if ot_v in ("up", "down"):
                        oo[okey] = (mno, ot_v)
                    elif ot_v == "stop":
                        if okey in oo:
                            del oo[okey]
                        else:
                            extra_o.append((pid, mno, okey))
            for n in m.findall("note"):
                tr_sv = (n.findtext("staff", "1"), n.findtext("voice", "1"))
                for tr_el in n.findall("./notations/ornaments/tremolo"):
                    trt = tr_el.attrib.get("type", "single")
                    if trt == "start":
                        otr[tr_sv] = mno
                    elif trt == "stop":
                        if tr_sv in otr:
                            del otr[tr_sv]
                        else:
                            extra_tr.append((pid, mno, tr_sv))
                p_el = n.find("pitch")
                u_el = n.find("unpitched")
                if p_el is not None:
                    key = (n.findtext("staff", "1"), n.findtext("voice", "1"), p_el.findtext("step"), p_el.findtext("alter", "0"), p_el.findtext("octave"))
                elif u_el is not None:
                    key = (n.findtext("staff", "1"), n.findtext("voice", "1"), u_el.findtext("display-step"), "u", u_el.findtext("display-octave"))
                else:
                    continue
                ts = [t.attrib.get("type") for t in n.findall("tie")]
                if "stop" in ts:
                    if ot.get(key):
                        ot[key].pop(0)
                    else:
                        orphan_t.append((pid, mno, key))
                if "start" in ts:
                    ot.setdefault(key, []).append(mno)
        for k, v in ow.items():
            unclosed_w.append((pid, k, v))
        for k, v in oo.items():
            unclosed_o.append((pid, k, v))
        for k, v in ot.items():
            if v:
                unclosed_t.append((pid, k, v))
        for k, v in otr.items():
            unclosed_tr.append((pid, k, v))
    return {
        "parts_count": len(root.findall("part")),
        "metronomes_count": len(metronomes),
        "sound_tempos_count": len(root.findall(".//sound[@tempo]")),
        "sound_dynamics_count": len(root.findall(".//sound[@dynamics]")),
        "sound_pizzicato_count": len(root.findall(".//sound[@pizzicato]")),
        "unclosed_wedges": len(unclosed_w),
        "extra_wedge_stops": len(extra_w),
        "unclosed_octaves": len(unclosed_o),
        "extra_octave_stops": len(extra_o),
        "unclosed_ties": len(unclosed_t),
        "orphan_tie_stops": len(orphan_t),
        "unclosed_tremolos": len(unclosed_tr),
        "extra_tremolo_stops": len(extra_tr),
        "unclosed_measure_repeats": len(unclosed_mrep),
    }


def cmd_compile(
    run_dir: Path,
    *,
    pages: str | None = None,
    agent_label: str = "desktop-agent-high",
    normalize_playback_terms: bool = True,
    allow_unfixed: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    win_out_dir = _windows_dir(run_dir)
    step2, _, jobs = load_step4_jobs(run_dir, pages=pages or None)
    if not jobs:
        raise RuntimeError(f"未在 {run_dir} 中找到第 4 步单元")
    layout_run_id = jobs[0].layout_run_id
    out_dir = run_dir / "step4_omr"
    s4a = _load_s4a(run_dir)
    u_map = {u["unit_key"]: u for u in s4a.get("units") or []}

    current_keys = {j.unit_key+"::"+wm["window_file"] for j in jobs
                    for wm in (u_map.get(j.unit_key) or {}).get("reading_windows", [])}
    sub_wins: dict[str, dict[str, Any]] = {}
    foreign_run_windows: list[dict[str, Any]] = []
    if win_out_dir.is_dir():
        for fp in sorted(win_out_dir.glob("*.json")):
            try:
                doc = json.loads(fp.read_text(encoding="utf-8"))
                if doc["unit_key"]+"::"+doc["window_file"] not in current_keys:
                    continue
                doc_lrid = str(doc.get("layout_run_id") or "").strip()
                doc_rname = str(doc.get("run_dir_name") or "").strip()
                if (doc_lrid and doc_lrid != str(layout_run_id)) or (doc_rname and doc_rname != run_dir.name):
                    foreign_run_windows.append({
                        "file": fp.name,
                        "doc_run_dir_name": doc_rname,
                        "expected_run_dir_name": run_dir.name,
                        "doc_layout_run_id": doc_lrid,
                        "expected_layout_run_id": str(layout_run_id),
                    })
                sub_wins[f"{doc['unit_key']}::{doc['window_file']}"] = doc
            except Exception:
                continue

    if foreign_run_windows:
        return {
            "ok": False,
            "blocked_by_foreign_run_windows": True,
            "run_dir": str(run_dir),
            "foreign_windows_count": len(foreign_run_windows),
            "foreign_windows": foreign_run_windows[:10],
            "message": (
                f"Compile blocked: {len(foreign_run_windows)} file(s) in agent_windows/ were copied from a different run directory "
                "(layout_run_id / run_dir_name mismatch). Delete those foreign files and re-inspect + save each window from this run's "
                "own prompts and images."
            ),
        }

    # Guard against skipping unresolved save_needs_fix windows without ever retrying them,
    # and NEVER silently compile a window with missing_measures > 0 (e.g. wrong-measure overwrite)
    unfixed_windows: list[dict[str, Any]] = []
    never_retried_unfixed: list[dict[str, Any]] = []
    missing_measure_windows: list[dict[str, Any]] = []
    for j in jobs:
        u4a = u_map.get(j.unit_key) or {}
        for wm in (u4a.get("reading_windows") or []):
            k = f"{j.unit_key}::{wm['window_file']}"
            doc = sub_wins.get(k)
            if not doc:
                continue
            iss_sum = doc.get("save_issue_summary") or {}
            att = int(doc.get("save_attempt") or 1)
            entry_info = {
                "unit_key": j.unit_key,
                "window_file": str(wm["window_file"]),
                "save_attempt": att,
                "issues": iss_sum,
            }
            if int(iss_sum.get("missing_measures") or 0) > 0:
                missing_measure_windows.append(entry_info)
            if not doc.get("save_needs_fix"):
                continue
            unfixed_windows.append(entry_info)
            if att < 2:
                never_retried_unfixed.append(entry_info)

    if missing_measure_windows and not allow_unfixed:
        return {
            "ok": False,
            "blocked_by_missing_measures": True,
            "run_dir": str(run_dir),
            "missing_measure_windows_count": len(missing_measure_windows),
            "missing_measure_windows": missing_measure_windows,
            "message": (
                f"Compile blocked: {len(missing_measure_windows)} saved window(s) have missing_measures > 0 "
                "(e.g. wrong global_m saved into the window, which would compile as blank whole rests). "
                "Re-save those window(s) with the correct global_m first (or pass --allow-unfixed)."
            ),
        }

    if never_retried_unfixed and not allow_unfixed:
        return {
            "ok": False,
            "blocked_by_unfixed_windows": True,
            "run_dir": str(run_dir),
            "unfixed_windows_count": len(never_retried_unfixed),
            "unfixed_windows": never_retried_unfixed,
            "message": (
                f"Compile blocked: {len(never_retried_unfixed)} window(s) still have save_needs_fix=true and were never retried "
                "(save_attempt=1). Re-inspect zoom_clean_path, fix & re-save those windows first; if a minor residual warning remains "
                "after retrying (save_attempt>=2), compile proceeds automatically (or pass --allow-unfixed)."
            ),
        }

    # An incomplete Agent run must never fall through to local recognition or whole-bar rests.
    delivery = _delivery(run_dir, snapshot=sub_wins, jobs=jobs)
    if not delivery["ok"]:
        return delivery

    expected_keys = {r["unit_key"] + "::" + r["window_file"]
                     for r in json.loads((_tasks_dir(run_dir)/"manifest.json").read_bytes())["windows"]}
    sub_wins = {k: v for k, v in sub_wins.items() if k in expected_keys}
    from app.step4_omr.agent_delivery import verify_layout
    layout_error = verify_layout(run_dir, jobs, u_map, sub_wins, _classify_unit)
    if layout_error:
        return layout_error

    # Guard against skipping a required 2nd spanner-apply retry when spanner-apply explicitly returned needs_spanner_retry=true
    _sa_state_chk = _tasks_dir(run_dir) / "spanner_apply_state.json"
    if _sa_state_chk.is_file() and not allow_unfixed:
        try:
            _sa_st = json.loads(_sa_state_chk.read_text(encoding="utf-8"))
            if bool(_sa_st.get("needs_spanner_retry")) and int(_sa_st.get("apply_count") or 0) < 2:
                return {
                    "ok": False,
                    "blocked_by_spanner_retry": True,
                    "run_dir": str(run_dir),
                    "spanner_apply_count": int(_sa_st.get("apply_count") or 0),
                    "octave_endpoint_mismatches": _sa_st.get("octave_endpoint_mismatches") or [],
                    "unverified_octave_units": _sa_st.get("unverified_octave_units") or [],
                    "unverified_hairpin_units": _sa_st.get("unverified_hairpin_units") or [],
                    "dense_bars_missing_slurs": _sa_st.get("dense_bars_missing_slurs") or [],
                    "next_action": str(_sa_st.get("next_action") or ""),
                    "message": (
                        "Compile blocked: 上一轮 spanner-apply 返回了 needs_spanner_retry=true（存在未核对的八度端点/发夹线/高密连线/微距疑点），"
                        "且尚未执行第 2 轮补扫。请先按 next_action 补跑 1 次 spanner-apply（第 2 轮后将自动放行 compile），"
                        "或在明确确认无需补扫时传 --allow-unfixed。"
                    ),
                }
        except Exception:
            pass

    stitched_units = []
    win_meta_by_unit_gm: dict[tuple[str, int], tuple[str, dict[str, Any], dict[str, Any]]] = {}
    from_agent = 0
    from_skip = 0
    from_local = 0
    for j in jobs:
        u4a = u_map.get(j.unit_key) or {}
        tier, _ = _classify_unit(j, u4a)
        u_wcs = []
        for wm in u4a.get("reading_windows") or []:
            k = f"{j.unit_key}::{wm['window_file']}"
            if k in sub_wins:
                u_wcs.append(sub_wins[k])
        if u_wcs:
            ms = stitch_unit_measures(j, u_wcs)
            missing_bars = [m["global_m"] for m in ms if m.get("vlm_notes") == "MISSING_FROM_VLM_FALLBACK_REST"]
            if missing_bars:
                return {"ok": False, "blocked_by_missing_measures": True, "unit_key": j.unit_key,
                        "measures": missing_bars, "message": "No export. Missing bar(s) after stitching."}
            for wc in u_wcs:
                wf = str(wc.get("window_file") or "")
                en_st = wc.get("entry_state") if isinstance(wc.get("entry_state"), dict) else {}
                ex_st = wc.get("exit_state") if isinstance(wc.get("exit_state"), dict) else {}
                for m_raw in (wc.get("measures") or []):
                    if not isinstance(m_raw, dict):
                        continue
                    gm_raw = int(m_raw.get("global_m") or 0)
                    if gm_raw <= 0:
                        continue
                    key_ug = (j.unit_key, gm_raw)
                    if key_ug not in win_meta_by_unit_gm or not bool(m_raw.get("_is_overlap")):
                        win_meta_by_unit_gm[key_ug] = (wf, en_st, ex_st)
            from_agent += 1
            u_model = agent_label
            u_trust = "vlm_first"
        elif tier == "skip":
            ms = _build_all_rest_measures(j)
            from_skip += 1
            u_model = "skip-all-rest"
            u_trust = "vlm_first"
        else:
            return {"ok": False, "blocked_by_missing_unit": True, "unit_key": j.unit_key,
                    "message": "No export. No saved transcription for this non-rest unit."}
        stitched_units.append({
            "unit_key": j.unit_key,
            "page_no": j.page_no,
            "system_idx": j.system_idx,
            "unit_idx": j.unit_idx,
            "track_ids": j.track_ids,
            "n_staves": j.n_staves,
            "is_unpitched": j.is_unpitched,
            "tier": tier,
            "trust_mode": u_trust,
            "model": u_model,
            "measures": ms,
        })

    oct_auto_closed = _guard_cross_window_octave_shifts(stitched_units, win_meta_by_unit_gm)

    step4b_doc = {
        "schema_version": "step4b_v2",
        "layout_run_id": layout_run_id,
        "model": agent_label,
        "density_routing": True,
        "dual_image": True,
        "trust_mode": "vlm_first",
        "agent_reviewed": True,
        "window_calls": list(sub_wins.values()),
        "units": stitched_units,
    }
    atomic_write_json(out_dir / "step4b_vlm_raw.json", step4b_doc)

    step4c_doc, stats_4c = run_step4c(
        run_dir,
        jobs,
        s4a,
        step4b_doc,
        max_rounds=0,
        enable_ghost_lookback=False,
        force=True,
    )
    xml_outputs = compile_preview_musicxml(
        step2,
        jobs,
        step4c_doc,
        out_dir,
        step4a_doc=s4a,
        trust_mode="vlm_first",
        normalize_playback_terms=normalize_playback_terms,
    )
    step5_summary = run_step5_synthesis(
        run_dir,
        trust_mode="vlm_first",
        normalize_playback_terms=normalize_playback_terms,
    )
    fs_path = Path(step5_summary["full_score"]["path"])
    audit = audit_musicxml_integrity(fs_path) if fs_path.is_file() else {}

    elapsed = round(time.perf_counter() - t0, 2)
    metrics = {
        "schema_version": "step4_metrics_v1",
        "run_dir": str(run_dir),
        "layout_run_id": layout_run_id,
        "config": {
            "preset": "high",
            "dual_image": True,
            "density_routing": True,
            "trust_mode": "vlm_first",
            "model_4b": agent_label,
        },
        "units_selected": len(jobs),
        "units_from_agent": from_agent,
        "units_skipped_all_rest": from_skip,
        "units_local_fallback": from_local,
        "step4c": stats_4c,
        "xml_outputs": [
            {
                "track_key": xo["track_key"],
                "part_name": xo["part_name"],
                "xml_path": xo["xml_path"],
                "status": xo["report"]["status"],
                "measures_total": xo["report"]["measures_total"],
                "measures_beat_exact": xo["report"]["measures_beat_exact"],
                "notes_and_rests": xo["report"]["notes_and_rests"],
                "slurs_start_stop": xo["report"]["slurs_start_stop"],
                "wedges_start_stop": xo["report"]["wedges_start_stop"],
            }
            for xo in xml_outputs
        ],
        "step5": step5_summary,
        "integrity_audit": audit,
        "octave_shift_auto_closed": oct_auto_closed,
        "unfixed_windows_warning": unfixed_windows,
        "total_elapsed_sec": elapsed,
    }
    from app.step4_omr.agent_delivery import audit_export
    metrics["delivery"] = delivery
    metrics["mark_audit"] = audit_export(stitched_units, fs_path) if fs_path.is_file() else {}
    from app.step4_omr.agent_quality import final_checks
    quality = final_checks(step5_summary["full_score"], metrics["mark_audit"], stitched_units,
                           fs_path, audit, stats_4c) if fs_path.is_file() else {"blockers":["missing_xml"],"warnings":[]}
    normalization = step5_summary.get("bar_structure_normalized") or {}
    if normalization.get("split_count") or normalization.get("merged_count"):
        quality["warnings"].append("bar_numbers_changed_check_splits_and_merges")
    metrics["quality"] = quality
    metrics["ok"] = fs_path.is_file() and not quality["blockers"]
    metrics["requires_review"] = bool(
        not metrics["ok"] or unfixed_windows or quality["warnings"] or metrics["mark_audit"].get("absent_in_export")
        or step5_summary["full_score"].get("status") != "OK")
    metrics["delivery_status"] = "draft" if metrics["requires_review"] else "verified_checks"
    if not metrics["ok"]:
        metrics["message"] = "Draft only. Automatic delivery blocked. Inspect quality, mark_audit and original bars."
        metrics["web_ui_sync"] = {"synced": False}
        atomic_write_json(out_dir / "step4_metrics.json", metrics)
        return metrics

    # Auto-sync compiled Step 5 MusicXML into ANY running web UI / desktop .exe window (any port!)
    import uuid as _uuid

    short_rid = run_dir.name.rsplit("_", 1)[-1] if "_" in run_dir.name else run_dir.name
    fs_file = str((step5_summary.get("full_score") or {}).get("file") or "")
    sync_id = _uuid.uuid4().hex[:12]
    sync_title = run_dir.name
    try:
        rj_doc = json.loads((run_dir / "step2_roster.json").read_text(encoding="utf-8"))
        sync_title = str((rj_doc.get("metadata") or {}).get("title") or "").strip() or run_dir.name
    except Exception:
        pass

    # 1) Always write the shared disk sync signal first so desktop .exe running on ANY port (8000, 8001, ...)
    #    picks up the new score automatically within 3 seconds without depending on port 8000!
    disk_synced = False
    try:
        sync_fp = get_roster_out_root().parent / "_agent_latest_sync.json"
        prev_seq = 0
        if sync_fp.is_file():
            try:
                prev_seq = int(json.loads(sync_fp.read_text(encoding="utf-8")).get("seq") or 0)
            except Exception:
                prev_seq = 0
        atomic_write_json(sync_fp, {
            "seq": prev_seq + 1,
            "sync_id": sync_id,
            "requires_review": metrics["requires_review"],
            "run_id": short_rid,
            "job_id": "",
            "file": fs_file,
            "title": sync_title,
            "completed_at": time.time(),
        })
        disk_synced = True
    except Exception:
        disk_synced = False

    # 2) Also notify port 8000 directly if reachable (using the exact same sync_id so no double-reload occurs)
    web_sync: dict[str, Any] = {
        "synced": disk_synced,
        "sync_id": sync_id,
        "run_id": short_rid,
        "file": fs_file,
        "url": "http://127.0.0.1:8000",
    }
    try:
        import httpx

        resp = httpx.post(
            "http://127.0.0.1:8000/api/agent/notify-complete",
            json={"run_id": short_rid, "run_dir": str(run_dir), "step5_file": fs_file, "sync_id": sync_id, "requires_review": metrics["requires_review"]},
            timeout=5.0,
            trust_env=False,
        )
        if resp.status_code == 200:
            sdata = resp.json()
            if sdata.get("ok"):
                web_sync.update({
                    "synced": True,
                    "run_id": sdata.get("run_id") or short_rid,
                    "preview_job_id": sdata.get("job_id"),
                    "preview_file": sdata.get("file"),
                })
    except Exception:
        pass
    web_sync["signal_written"] = disk_synced
    web_sync["display_confirmed"] = False
    metrics["web_ui_sync"] = web_sync
    atomic_write_json(out_dir / "step4_metrics.json", metrics)
    return metrics


def _execution_rules(py_cmd: str, run_dir=None) -> str:
    rd = str(run_dir) if run_dir is not None else "<run_dir>"
    cli = f'"{py_cmd}" -X utf8 -m app.agent_step4_cli'
    return (
        "You are the desktop vision Agent. Process the local images yourself. "
        "All parallel counts below are OPTIONAL upper bounds. When unavailable or limited, "
        "use fewer workers or run serially for ANY number of windows. Never wait for another Agent.\n"
        "Resume the specified run with its existing profile and pages when a manifest already exists. "
        "Prepare once per layout. Repeat only after a layout correction. "
        f'After each batch and on resume run `{cli} status --brief --run-dir "{rd}"`. '
        'Read each clean image before comparing the draft. Inspect meter_strips and key_clef_summary against the page. Write the verified time_sig on the first bar of EVERY window and every change. Use attributes_changes with staff, at_event_idx=0 and fifths for key changes. Check tuplets, accidentals, cue notes, multirests, dots, ties and slurs separately. Preserve genuine pickups and free passages. Never force a fit by changing notes, inventing meters or hiding barlines. Resolve first_quality_repair from the original. If a grid is wrong, fix Step 3 once, prepare again and reread renumbered windows. When evidence is insufficient report the exact unresolved window and preserve progress.\n'
        "Take first_required_retry, then first_pending. Review the original for each window, "
        "including all printed expression and tempo text, tenuto/staccato/accent, technique, dynamics, "
        "wedges and slurs. Missing or unclear marks require visual checking, never invented notation. "
        "Save immediately. A residual warning after review is not a reason to abandon other windows. "
        "No early compilation or placeholder rests. Report actual remaining counts if interrupted.\n"
        "MANDATORY final step inside the existing workflow, after all saves and any spanner patches, before compile: "
        f'`{cli} marks-review --run-dir "{rd}"`. '
        "Compare the indicated original page and every window to saved_marks. Check rests, text above AND below, "
        "articulations, dynamics, wedge direction, ties and phrase ends. If a mark was missed, correct the saved "
        "window with save, preserving notes, then fetch a fresh review_token. "
        "Only after looking at the images repeat marks-review with --confirm PAGE --token TOKEN "
        '--evidence "<page-review.json>". For pages containing notes write a UTF-8 JSON object following evidence_schema, keyed by window number as a string. Each sounding window requires one sounding bar m, its meter, a specific detail including a pitch or beat number, the whole window\'s marks categories and key_changes (ordered fifths). Use verified_absent=true only after checking both margins, and free_reason for free meter. For rest-only pages use a detailed note. Generic checklists are rejected. '
        "Continue with the next returned page until ready_to_compile is true. Never automate confirmations. "
        "Follow all remaining checks, then compile. If blocked, use the returned action and retry. "
        "Use quality.final_exact and quality.final_total from the final file. For WARN, inspect quality.residual, return to the original and do one targeted correction pass, refresh reviews and recompile only after corrections. Label remaining requires_review as draft. A sync signal alone does not prove display. For persistent failure run diagnostic-zip --run-dir \"<run_dir>\" locally and tell the user it includes score data and paths. Never upload it.\n"
    )


def build_agent_handoff_prompt(
    run_dir: Path | None = None,
    *,
    pages: str = "",
    profile: str = "standard",
    lang: str | None = None,
) -> str:
    """Build a ready-to-paste universal English handoff prompt for desktop Agents.

    - profile='standard': Universal high-preset prompt (4-5 bar windows, suited for strong models).
    - profile='precision': Weak-Model High-Precision prompt (1-2 bar ultra-zoomed windows,
      concise cheat-sheet, mandatory echo_summary & mark_omission_alerts check, small batches).
    - lang: User's selected UI/output language; execution instructions stay in universal English,
      while the Agent is asked to write its final summary to the user in `lang`.
    """
    from app.i18n import get_lang_meta

    lmeta = get_lang_meta(lang)
    reply_lang_line = (
        f" Write your final summary report to the user in {lmeta['english_name']} ({lmeta['native_name']})."
    )
    prof_low = str(profile or "").strip().lower()
    prof = prof_low if prof_low in ("standard", "precision", "workbuddy") else "standard"
    py_exe = PROJECT_ROOT / "runtime" / "python" / "python.exe"
    py_cmd = str(py_exe) if py_exe.is_file() else sys.executable
    rd_flag = f' --run-dir "{run_dir}"' if run_dir is not None else ""
    pg_flag = f' --pages "{pages.strip()}"' if pages.strip() else ""
    target_desc = f"run directory `{run_dir}`" if run_dir is not None else "the latest local Step 3 completed score run"

    contemp_on = False
    if run_dir is not None:
        for _cfg_name in ("step3_page_layout.json", "step2_roster.json"):
            _cfg_p = Path(run_dir) / _cfg_name
            if _cfg_p.is_file():
                try:
                    _cfg_d = json.loads(_cfg_p.read_text(encoding="utf-8"))
                    if bool(_cfg_d.get("contemporary_extension")):
                        contemp_on = True
                        break
                except Exception:
                    pass
    web_rule_en = (
        "- **Contemporary Mode Web Lookup Limit**: NEVER search this piece's score/MIDI or guess notes from composer style; "
        "you may run AT MOST 1 web lookup per unfamiliar contemporary symbol/technique solely to verify its standard MusicXML 4.0 / SMuFL definition (all notes must come 100% from the local engraved images)."
        if contemp_on
        else "- NEVER call `WebSearch`, `WebFetch`, or any browser/internet tool to search scores or titles (100% of notes must come from the local engraved images)."
    )
    web_rule_zh = (
        "禁止联网搜本曲原谱/MIDI或按作曲家风格猜音（现代技法模式已开启：遇到不认识的特殊现代记号/奏法允许每种最多联网查 1 次标准 MusicXML 4.0 / SMuFL 定义）"
        if contemp_on
        else "禁止联网搜谱"
    )

    if prof == "workbuddy":
        skill_path = PROJECT_ROOT / "agent_skill" / "notelens-workbuddy" / "SKILL.md"
        read_skill_path = PROJECT_ROOT / "app" / "step4_omr" / "prompts" / "step4_read_skill_precision.md"
        rd_str = str(run_dir) if run_dir is not None else "<RUN_DIR>"
        return _execution_rules(py_cmd, run_dir) + (
            f"请严格按 NoteLens 弱模型高精度微距协议（WorkBuddy / Qoder / 千问 / DeepSeek / 混元通用）完成 {target_desc} 的第 4 步识谱与第 5 步总谱编译。\n"
            f"**只机械执行下方 5 步，禁止任何自由发挥、禁止写自定义脚本、{web_rule_zh}、禁止读项目 `.py` 源码：**\n\n"
            f"【运行环境】\n"
            f"- 项目根目录：`{PROJECT_ROOT}`\n"
            f"- 便携 Python：`\"{py_cmd}\"`（环境变量 `PYTHONUTF8=1`、`PYTHONPATH={PROJECT_ROOT}{os.pathsep}{_COPISTERIA_SRC}`）\n"
            f"- 技能与字段速查卡：`{skill_path}` 与 `{read_skill_path}`\n\n"
            f"【硬性防循环红线】\n"
            f"1. **阶段 0 看图验真**：先看 `manifest.json` 里的 `vision_probe_window.view_image_path`，报出橙色小节号和前 3 个 `#序号:音高` 红标；若看图工具未返回真实像素立刻停机告知用户。\n"
            f"2. **纯空白休止窗已自动跳过 + 快慢分流控时**：`manifest.json` 中 `out_path` 已存在的窗口直接跳过。Step 2b / `set-meters` 直接看 `left_strip_image` 与 `meter_strips`，对青色 `high` 票无矛盾直接锁，禁反复 `vision_crop` 耗步数；第 3 步标有 `✅ 底稿已恰好满拍` 且无超/欠拍告警的干净窗看图快检后直接沿用骨架 1 次过，把精修时间留给 `⚠️ 骨架超/欠拍` 疑难窗。**不设硬性时长上限，严禁以时间紧为由写循环批量 `save`、跳看图或跳过 `review-sheet`**。\n"
            f"3. **音位锁定、只加不删、严禁跨目录抄旧 JSON**：每窗看主图（`view_image_path`）与全部附带 `macro_views` 微距图；**常规五线谱直接锁定保留 Copista 底稿的字母与八度（不擅自挪线间或改八度，严禁删真音凑拍数），只允许新增底稿漏检音或共用符头反向符干低音**；把全部精力集中在：**升降号（`#`/`b`/`bb`/`##`/`♮`）、中途换谱号（`attributes_changes[].clef`）、32分符杠与连音 `tuplet`、同音延音线 `ties`（勿写成 `slurs`）、琶音 `arpeggiate` 与全部表情/奏法记号**；硬报错（节拍/漏音/音位漂移/漏重降）单窗最多 `save` 3 次，看到 `stop_retrying: true` 立刻推进下一窗，严禁批量提前开图、严禁从历史 run 目录复制 `agent_windows/*.json`。\n\n"
            f"【标准 5 步执行流】\n"
            f"1. **读字段卡并准备微距任务包**：读 1 遍 `{skill_path}` 与 `{read_skill_path}`，然后运行：\n"
            f'   `"{py_cmd}" -X utf8 -m app.agent_step4_cli prepare --profile workbuddy{rd_flag}{pg_flag}`\n'
            f"   读取生成的 `manifest.json`，用 `vision_probe_window.view_image_path` 完成阶段 0 验真。\n"
            f"2. **跨声部拍号对照锁表（每页仅运行 1 次 `set-meters`）**：结合 `manifest.json` 里的 `meter_candidates` 与 `meter_strips` 纵向对照图确认每小节拍号（青色 `high` 采纳多数票并看图核实无矛盾、灰色 `carry` 沿用前一小节、橙色 `visual_check` 以图像实读为准、紫色 `cadenza?` 核对原图若确为无小节线自由华彩则锁为 `\"unmeasured\"`），写入 `{rd_str}/step4_omr/agent_tasks\\_tmp_meters.json` 并运行 1 次：\n"
            f'   `"{py_cmd}" -X utf8 -m app.agent_step4_cli set-meters{rd_flag} "{rd_str}/step4_omr/agent_tasks\\_tmp_meters.json"`\n'
            f"   进入第 3 步后严禁中途再跑 `set-meters` 改拍号。\n"
            f"3. **逐窗串行精读与保存（每次只处理 1 个未完成窗口）**：读该窗 `prompt_path`（含顶部锁定拍号、分声部 `↑/↓` 与 `~tie` 底稿、高密小节可编辑 JSON 骨架、单声部连音算术参考与漏标雷达）→ 看 `view_image_path` 与全部 `macro_views`（已避开符杠按拍切分的高清放大图）→ 在底稿骨架上原地修正错音/重降 `bb`(`flat-flat`)/重升 `×`(`double-sharp`)/连音 `tuplet`/小倚音 `grace:true`/共用符头反向符干低音声部，补全 `slurs`/`ties`/力度/颤音 `trill-mark`/延长号 `fermata`/法语词，跨谱表符杠归入同一 `voice` 用 `staff:1/2` 区分（**`8va`/`8vb` 八度移位虚线统一留到第 4 步 `spanner-apply` 对照 R2 标尺写入，单窗阶段勿盲猜端点或把 `2 Ped.` 错写成 `15mb`**）→ 把**单行紧凑 JSON** 覆写到 `_tmp_win.json` 并运行：\n"
            f'   `"{py_cmd}" -X utf8 -m app.agent_step4_cli save{rd_flag} --agent workbuddy-weak <unit_key> <window_file> "{rd_str}/step4_omr/agent_tasks\\_tmp_win.json"`\n'
            f"   若 `stop_retrying` 为 `false`（尤其遇到 `HARD_FIX` 漏音/重降打回），必须打开返回的 `macro_views_for_fix` 微距图把漏删的底稿真音与记号补齐后重存；看到 `stop_retrying: true` 立刻下一窗。\n"
            f"4. **残余告警扫尾 + 打包补扫跨小节演奏法与八度线（常规 1 轮，遇 `needs_spanner_retry: true` 必须补跑第 2 轮）**：\n"
            f'   - 运行 `"{py_cmd}" -X utf8 -m app.agent_step4_cli review-sheet{rd_flag}`；若 `flagged_count > 0` 看拼图及附带 C 档图集中补修 1 次并重存（已开放 1 次定向补救额度）。\n'
            f'   - 运行 `"{py_cmd}" -X utf8 -m app.agent_step4_cli spanner-prepare{rd_flag}{pg_flag}`，读取 `spanner_manifest.json`，依次看打包好的 R2 `plates[]`（顶部 `RH#`/底部 `LH#` 0 起始标尺）、`corridor_d_sheets[]` 与 `micro_zoom_sheets[]`，把渐强 `<`(crescendo)/渐弱 `>`(diminuendo) 发夹线、全部 `8va`/`8vb`（按 `octave_checklist` 与 R2 标尺精确对齐）、跨小节大圆滑线/延音线、纯文字演奏法(`pizz.`/`arco`/速度表情词)、踏板/颤音/保持音/微距变音修正写成紧凑补丁 `_tmp_spanner_patch.json`（不改已有音高与拍数），运行：\n'
            f'     `"{py_cmd}" -X utf8 -m app.agent_step4_cli spanner-apply{rd_flag} "{rd_str}/step4_omr/agent_tasks/_tmp_spanner_patch.json"`\n'
            f"     若返回 `needs_spanner_retry: true`，**必须**按返回的 `octave_endpoint_mismatches`/`unverified_*`/`dense_bars_missing_slurs` 补看对应图并补跑第 2 轮 `spanner-apply`（上限 2 轮，不得跳过，否则 `compile` 会拦截）。\n"
            f"5. **核对并编译导出**：运行 `status{rd_flag}` 确认 `pending_windows == 0`，完成 marks-review 后运行：\n"
            f'   `"{py_cmd}" -X utf8 -m app.agent_step4_cli compile{rd_flag} --agent workbuddy-weak{pg_flag}`\n'
            f"   汇报锁定拍号表、总窗口数、节拍匹配率、DTD 校验与导出 `.musicxml` 路径（已自动同步到 http://127.0.0.1:8000 第 5 步看谱试听）。{reply_lang_line}"
        )

    if prof == "precision":
        skill_path = PROJECT_ROOT / "agent_skill" / "omr-step4-precision" / "SKILL.md"
        read_skill_path = PROJECT_ROOT / "app" / "step4_omr" / "prompts" / "step4_read_skill_precision.md"
        return _execution_rules(py_cmd, run_dir) + (
            f"Execute Step 4 High-Precision OMR (Weak-Model Precision Profile) and Step 5 MusicXML synthesis for {target_desc}. "
            f"**Follow ONLY the exact 4 steps below mechanically — ZERO improvisation or extra actions:**\n\n"
            f"[STRICTLY FORBIDDEN — DO NONE OF THESE]\n"
            f"- **BLIND-CLIENT / NO-VISION EARLY STOP**: On the very first image you open, check whether your image viewer tool actually exposes visual image pixels. If the tool returns ONLY a file path, blob ID, metadata stub, or placeholder text without visible image content — or your active model lacks native image vision — **STOP IMMEDIATELY**; do NOT guess notes from filenames or musical memory, and tell the user this desktop client cannot view score images.\n"
            f"{web_rule_en}\n"
            f"- NEVER write Python/PIL image-cropping scripts, custom validators, or benchmark scripts (this profile already slices dense bars into crisp 1-2 bar zoomed images, and `save`/`compile` run all checks).\n"
            f"- NEVER edit or read any `.py` source files under `{PROJECT_ROOT}`, and NEVER run `ls`/`grep` to explore directories (every exact file path is inside `manifest.json`; leftover files in `agent_windows/` from other profiles are ignored automatically by `compile`).\n"
            f"- Parallel subagent rule: if pending windows `<= 4`, process directly; if `5-12`, spawn **2-3 parallel subagents** (3-4 windows each) if supported (otherwise run sequentially); if `> 12`, optionally spawn **3-5 parallel subagents** (4-6 windows each, relay batches until done). **NEVER spawn a review-only subagent.**\n\n"
            f"[ONLY ALLOWED 4 STEPS]\n"
            f"1. **Read the concise cheat-sheet ONLY**: Read `{skill_path}` and `{read_skill_path}` (includes 4 single-line JSON templates; do NOT read the long standard spec).\n"
            f"2. **Prepare zoomed window manifest**: From `{PROJECT_ROOT}`, set `PYTHONUTF8=1` and `PYTHONPATH={PROJECT_ROOT}{os.pathsep}{_COPISTERIA_SRC}`, and run:\n"
            f'   `"{py_cmd}" -X utf8 -m app.agent_step4_cli prepare --profile precision{rd_flag}{pg_flag}`\n'
            f"   Read the generated `manifest.json` directly.\n"
            f"3. **Strict 1-window-at-a-time pipeline (view 1 window -> immediately `save` it; NEVER batch-open all images upfront and NEVER abort mid-run)**:\n"
            f"   - Skip already-saved windows. For each pending window, read ONLY its `prompt_path` (check the Per-Bar Mark Radar and high key-signature alerts), `zoom_clean_path` (PRIMARY ground truth), and `anchored_path` (colored staff-line guide). Do NOT pre-open later windows.\n"
            f"   - Critical notation rules: MusicXML `8va` (1 octave higher) MUST use `\"shift_type\":\"down\"`, `8vb` (1 octave lower) uses `\"shift_type\":\"up\"`, end hook uses `\"stop\"` (close inside the window when the dashed hook ends, or set `exit_state.octave_shift` if it genuinely continues); NEVER invent an unprinted time signature (e.g. `5/4`, `6/4`) to absorb miscounted subdivisions — recount in the printed meter; for guitar/bass rhythmic slash strums with no printed fret digits, set `\"notehead\":\"slash\"` and OMIT `string`/`fret`.\n"
            f"   - Write **compact single-line JSON** (no indentation/newlines) to a unique temp file and run:\n"
            f'     `"{py_cmd}" -X utf8 -m app.agent_step4_cli save{rd_flag} <unit_key> <window_file> <tmp_json_path>`\n'
            f"   - Inspect `needs_fix`, `octave_shift_check`, `meter_change_check`, `mark_omission_alerts`, and `echo_summary`: if any error or genuine omission is flagged, re-check `zoom_clean_path` and re-save (max 2 retries per window; NEVER ignore `needs_fix: true` on try 1 or `compile` will block). If a minor beat warning remains after retrying, **NEVER stop or abort** — keep your best transcription and proceed to the next window.\n"
            f"4. **Verify completion & compile**: Run `status` to confirm `pending_windows == 0`, then finish the required marks-review and run (after required visual review, `compile` checks the final file):\n"
            f'   `"{py_cmd}" -X utf8 -m app.agent_step4_cli compile{rd_flag}{pg_flag}`\n'
            f"   Report beat exact rate, DTD violations, `integrity_audit`, any residual bar warnings, and exported file paths (auto-synced to http://127.0.0.1:8000 Tab 5).{reply_lang_line}"
        )

    skill_path = PROJECT_ROOT / "agent_skill" / "omr-step4-high" / "SKILL.md"
    read_skill_path = PROJECT_ROOT / "app" / "step4_omr" / "prompts" / "step4_read_skill.md"
    return _execution_rules(py_cmd, run_dir) + (
        f"Execute Step 4 High-Preset 5-Layer OMR and Step 5 MusicXML synthesis for {target_desc}. "
        f"**Follow ONLY the exact 4 steps below — ZERO improvisation or extra actions:**\n\n"
        f"[STRICTLY FORBIDDEN — DO NONE OF THESE]\n"
        f"- **BLIND-CLIENT / NO-VISION EARLY STOP**: On the very first image you open, check whether your image viewer tool actually exposes visual image pixels. If the tool returns ONLY a file path, blob ID, metadata stub, or placeholder text without visible image content — or your active model lacks native image vision — **STOP IMMEDIATELY**; do NOT guess notes from filenames or musical memory, and tell the user this desktop client cannot view score images.\n"
        f"{web_rule_en}\n"
        f"- NEVER write Python/PIL image-cropping scripts, custom validators, or benchmark scripts (`zoom_clean_path` is already zoomed, and `save`/`compile` run complete verification).\n"
        f"- NEVER edit or read any `.py` source files under `{PROJECT_ROOT}`, and NEVER run `ls`/`grep` to explore directories (every exact file path is inside `manifest.json`).\n"
        f"- Parallel subagent rule (Strong Model, Short-Batch Relay): if pending windows `<= 3`, process directly; if `4-8`, spawn **2-3 parallel subagents** (disjoint units/pages) if supported (otherwise run sequentially); if `9-20`, optionally spawn **3-5 parallel subagents** (`<= 6` windows each); if `> 20`, optionally keep **4-6 concurrent parallel subagents** running in **short relay batches of 8-10 windows per subagent** (NEVER assign `> 12` windows to one subagent — accumulating 40-100+ high-res images in a single subagent context slows later turns 4-5x; when a wave finishes, immediately launch the next disjoint 8-10 window wave until `pending_windows == 0`). **NEVER spawn a review-only subagent.**\n\n"
        f"[ONLY ALLOWED 4 STEPS]\n"
        f"1. **Read the spec**: Read `{skill_path}` and `{read_skill_path}` in full.\n"
        f"2. **Prepare window manifest**: From `{PROJECT_ROOT}`, set `PYTHONUTF8=1` and `PYTHONPATH={PROJECT_ROOT}{os.pathsep}{_COPISTERIA_SRC}`, and run:\n"
        f'   `"{py_cmd}" -X utf8 -m app.agent_step4_cli prepare{rd_flag}{pg_flag}`\n'
        f"   Read the generated `manifest.json` directly.\n"
        f"3. **Strict 1-window-at-a-time pipeline (view 1 window -> immediately `save` it; NEVER batch-open all images upfront and NEVER abort mid-run)**:\n"
        f"   - For each pending window, read ONLY its `prompt_path`, `zoom_clean_path` (zoomed original engraving — PRIMARY ground truth), and `anchored_path` (5-color staff-line guide + Copista anchors). Do NOT pre-open later windows, and NEVER blindly copy Copista anchors.\n"
        f"   - Critical notation rules: MusicXML `8va` (1 octave higher) MUST use `\"shift_type\":\"down\"`, `8vb` (1 octave lower) uses `\"shift_type\":\"up\"`, end hook uses `\"stop\"` (close inside the window when the dashed hook ends, or set `exit_state.octave_shift` if it genuinely continues); NEVER invent an unprinted time signature (e.g. `5/4`, `6/4`) to absorb miscounted subdivisions — recount in the printed meter; for guitar/bass rhythmic slash strums with no printed fret digits, set `\"notehead\":\"slash\"` and OMIT `string`/`fret`.\n"
        f"   - Write **compact single-line JSON** (no indentation/newlines) to a unique temp file and run:\n"
        f'     `"{py_cmd}" -X utf8 -m app.agent_step4_cli save{rd_flag} <unit_key> <window_file> <tmp_json_path>`\n'
        f"   - Inspect `needs_fix` (and `octave_shift_check` / `meter_change_check` if present): if `true`, re-check `zoom_clean_path` and re-save (max 2 retries per window; resolve first_required_retry and first_quality_repair before compiling). If a minor beat warning remains after retrying, **NEVER stop or abort** — keep your best transcription and proceed to the next window.\n"
        f"4. **Verify completion & compile**: Run `status` to confirm `pending_windows == 0`, then finish the required marks-review and run (after required visual review, `compile` checks the final file):\n"
        f'   `"{py_cmd}" -X utf8 -m app.agent_step4_cli compile{rd_flag}{pg_flag}`\n'
        f"   Report beat exact rate, DTD violations, `integrity_audit`, any residual bar warnings, and exported file paths (auto-synced to http://127.0.0.1:8000 Tab 5).{reply_lang_line}"
    )


def cmd_init(
    pdf_path: Path,
    *,
    pages: str = "",
    enable_band: bool = False,
    enable_contemporary: bool = False,
    profile: str = "standard",
) -> dict[str, Any]:
    """Zero-API full bootstrap for desktop Agents: Step 2 local roster -> Step 3 slicing -> Step 4a prepare."""
    import datetime
    import shutil
    import uuid
    from app.score_cropper import run_step3_cropping
    from app.score_roster import run_step2_roster

    src_pdf = Path(pdf_path).expanduser().resolve()
    if not src_pdf.is_file():
        raise FileNotFoundError(f"Score file not found: {src_pdf}")

    root = get_roster_out_root()
    root.mkdir(parents=True, exist_ok=True)
    run_id = uuid.uuid4().hex[:10]
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", src_pdf.stem).strip("._ ") or "score"
    out_dir = root / f"{stem}_{ts}_{run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    img_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
    if src_pdf.suffix.lower() in img_exts:
        from PIL import Image
        dst_pdf = out_dir / f"{stem}.pdf"
        with Image.open(src_pdf) as im:
            im.convert("RGB").save(str(dst_pdf), "PDF", resolution=200.0)
    else:
        dst_pdf = out_dir / src_pdf.name
        shutil.copy2(src_pdf, dst_pdf)

    roster = run_step2_roster(
        dst_pdf,
        out_dir,
        pages_spec=str(pages or "").strip(),
        local_only=True,
        enable_band_extension=bool(enable_band),
        enable_contemporary_extension=bool(enable_contemporary),
        mode="sequential",
        include_left_strip=True,
        dpi=200,
    )
    step3_layout = run_step3_cropping(roster, out_dir, skip_missing_coords=True)
    prof_low = str(profile or "").strip().lower()
    prof = prof_low if prof_low in ("standard", "precision", "workbuddy") else "standard"
    prep = cmd_prepare(out_dir, pages=(str(pages or "").strip() or None), profile=prof)

    pages_list = roster.get("pages") or []
    s2_conflicts = sum(1 for p in pages_list if p.get("needs_human_check") and not p.get("excluded"))
    numbered_pages = [
        str(out_dir / "pages_numbered" / f"page_{int(p['page_no']):03d}_numbered.jpg")
        for p in pages_list
        if not p.get("excluded") and (out_dir / "pages_numbered" / f"page_{int(p['page_no']):03d}_numbered.jpg").is_file()
    ]
    s3_pages = step3_layout.get("pages") or []
    grid_pages = [
        str(out_dir / "step3_crops" / "pages_grid" / str(p.get("grid_file") or ""))
        for p in s3_pages
        if p.get("grid_file") and (out_dir / "step3_crops" / "pages_grid" / str(p.get("grid_file") or "")).is_file()
    ]
    s3_crit_doubts = sum(
        1
        for p in s3_pages
        for u in (p.get("units") or [])
        for d in (u.get("doubts") or [])
        if d.get("severity") == "critical"
    )
    s3_barline_suspects = sum(1 for p in s3_pages if p.get("barline_suspect"))

    return {
        "ok": True,
        "run_id": run_id,
        "run_dir": str(out_dir),
        "profile": prof,
        "step2_tracks": len(roster.get("tracks") or []),
        "step2_active_pages": sum(1 for p in pages_list if not p.get("excluded")),
        "step2_conflict_pages": s2_conflicts,
        "step3_units": int(step3_layout.get("total_units") or 0),
        "step3_critical_doubts": s3_crit_doubts,
        "step3_barline_suspects": s3_barline_suspects,
        "numbered_pages": numbered_pages,
        "grid_pages": grid_pages,
        "manifest_path": prep.get("manifest_path"),
        "total_windows": prep.get("active_windows_total", 0),
        "pending_windows": prep.get("pending_windows", 0),
    }


def _load_json_arg(raw_or_path: str) -> dict[str, Any]:
    s = str(raw_or_path or "").strip()
    if not s:
        raise ValueError("Empty JSON argument")
    p = Path(s)
    if not s.startswith("{") and p.is_file():
        return json.loads(p.read_text(encoding="utf-8-sig"))
    return json.loads(s)


def _summarize_step3_triage(out_dir: Path, layout: dict[str, Any]) -> dict[str, Any]:
    pages_out: list[dict[str, Any]] = []
    crit_n = 0
    warn_n = 0
    barline_suspect_pages: list[int] = []
    for p in (layout.get("pages") or []):
        pno = int(p.get("page_no") or 0)
        gfile = str(p.get("grid_file") or "")
        gpath = out_dir / "step3_crops" / "pages_grid" / gfile if gfile else None
        from app.step4_omr.agent_quality import layout_checks
        check_rows = layout_checks(p)
        bsus = bool(p.get("barline_suspect") or check_rows)
        if bsus:
            barline_suspect_pages.append(pno)
        flagged_units: list[dict[str, Any]] = []
        for u in (p.get("units") or []):
            raw_doubts = [
                d for d in (u.get("doubts") or [])
                if isinstance(d, dict) and str(d.get("severity") or "") in ("critical", "warning")
            ]
            if not raw_doubts:
                continue
            doubts: list[dict[str, Any]] = []
            for d in raw_doubts:
                if d.get("severity") == "critical":
                    crit_n += 1
                else:
                    warn_n += 1
                d_copy = dict(d)
                df = str(d_copy.get("detail_file") or "").strip()
                if df:
                    resolved_dp = ""
                    for cand_dir in (
                        out_dir / "step3_crops" / "doubts",
                        out_dir / "step3_crops" / "ghost",
                        out_dir / "step3_crops" / "details",
                        out_dir / "step3_crops",
                    ):
                        cp = cand_dir / df
                        if cp.is_file():
                            resolved_dp = str(cp)
                            break
                    d_copy["detail_image"] = resolved_dp
                doubts.append(d_copy)
            ghost_f = str(u.get("ghost_file") or "")
            ghost_p = out_dir / "step3_crops" / "ghost" / ghost_f if ghost_f else None
            flagged_units.append({
                "unit_idx": int(u.get("unit_idx") or 0),
                "unit_key": str(u.get("unit_key") or ""),
                "track_names": list(u.get("track_names") or []),
                "c_top": u.get("c_top"),
                "c_bot": u.get("c_bot"),
                "ghost_image": str(ghost_p) if ghost_p and ghost_p.is_file() else "",
                "doubts": doubts,
            })
        pages_out.append({
            "page_no": pno,
            "grid_image": str(gpath) if gpath and gpath.is_file() else "",
            "barline_suspect": bsus,
            "visual_checks": check_rows,
            "bar_counts": [s.get("measure_count") for s in p.get("systems", [])],
            "barline_suspect_reason": str(p.get("barline_suspect_reason") or ""),
            "units_count": len(p.get("units") or []),
            "flagged_units": flagged_units,
        })
    total_units = int(layout.get("total_units") or 0)
    if total_units <= 0:
        total_units = sum(int(pg.get("units_count") or 0) for pg in pages_out)
    return {
        "ok": True,
        "run_dir": str(out_dir),
        "total_units": total_units,
        "critical_doubts": crit_n,
        "total_measures": layout.get("total_measures"),
        "patch_schema": {"barline_overrides":[{"page_no":1,"systems_xs":{"1":["left","internal x values","right"]}}]},
        "check": "Count every system on the grid. Check stems, wide boxes, multirests and small alternatives. Exclude a confirmed ossia from the linear part in step2-apply and reslice.",
        "warning_doubts": warn_n,
        "barline_suspect_pages": barline_suspect_pages,
        "needs_triage": bool(crit_n > 0 or warn_n > 0 or barline_suspect_pages),
        "pages": pages_out,
    }


def cmd_step2_prepare(
    pdf_path: Path,
    *,
    pages: str = "",
    enable_band: bool = False,
    enable_contemporary: bool = False,
) -> dict[str, Any]:
    """Step 2a ($0): Render numbered page images, left strips, and OpenCV staff anchors for Agent AI vision."""
    import datetime
    import shutil
    import uuid
    from app.score_roster import run_step2_roster

    src_pdf = Path(pdf_path).expanduser().resolve()
    if not src_pdf.is_file():
        raise FileNotFoundError(f"Score file not found: {src_pdf}")

    root = get_roster_out_root()
    root.mkdir(parents=True, exist_ok=True)
    run_id = uuid.uuid4().hex[:10]
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", src_pdf.stem).strip("._ ") or "score"
    out_dir = root / f"{stem}_{ts}_{run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    img_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
    if src_pdf.suffix.lower() in img_exts:
        from PIL import Image
        dst_pdf = out_dir / f"{stem}.pdf"
        with Image.open(src_pdf) as im:
            im.convert("RGB").save(str(dst_pdf), "PDF", resolution=200.0)
    else:
        dst_pdf = out_dir / src_pdf.name
        shutil.copy2(src_pdf, dst_pdf)

    roster = run_step2_roster(
        dst_pdf,
        out_dir,
        pages_spec=str(pages or "").strip(),
        local_only=True,
        enable_band_extension=bool(enable_band),
        enable_contemporary_extension=bool(enable_contemporary),
        mode="sequential",
        include_left_strip=True,
        dpi=200,
    )
    pages_brief: list[dict[str, Any]] = []
    for p in (roster.get("pages") or []):
        pno = int(p.get("page_no") or 0)
        anchors_brief = [
            {
                "staff_id": int(a.get("staff_id") or 0),
                "system_idx": int(a.get("system_idx") or 1),
                "staff_lines": int(a.get("staff_lines") or 5),
                "staff_type": str(a.get("staff_type") or "5-line"),
                "y0": round(float(a.get("y0") or 0.0), 1),
                "y1": round(float(a.get("y1") or 0.0), 1),
            }
            for a in (p.get("local_anchors") or p.get("resolved_staves") or [])
        ]
        from statistics import median
        sizes = [a["y1"]-a["y0"] for a in anchors_brief if a["staff_lines"] == 5 and a["y1"] > a["y0"]]
        small = [a["staff_id"] for a in anchors_brief if len(sizes)>=3 and a["staff_lines"]==5
                 and 0 < a["y1"]-a["y0"] < .82 * median(sizes)]
        pages_brief.append({
            "page_no": pno,
            "check_small_staff_ids": small,
            "excluded": bool(p.get("excluded")),
            "page_category": str(p.get("page_category") or "music"),
            "raw_image": str(p.get("raw_image") or ""),
            "numbered_image": str(p.get("numbered_image") or ""),
            "left_strip_image": str(p.get("left_strip_image") or ""),
            "anchors": anchors_brief,
        })
    active_cnt = sum(1 for x in pages_brief if not x["excluded"])
    all_non_music = active_cnt == 0
    return {
        "ok": True,
        "run_id": run_id,
        "run_dir": str(out_dir),
        "pages_count": len(pages_brief),
        "active_pages": active_cnt,
        "all_non_music": all_non_music,
        "should_stop": all_non_music,
        "stop_reason": (
            "No sheet-music pages detected (all pages screened as non-music / cover / blank). "
            "Verify 1 page image if unsure; if confirmed non-sheet-music, STOP immediately and do NOT run Steps 2b-5."
            if all_non_music else ""
        ),
        "pages": pages_brief,
        "step2_patch_schema_hint": {
            "full_page_example": {
                "metadata": {"score_mode": "concert", "uses_key_signatures": True},
                "pages": [
                    {
                        "page_no": 1,
                        "staves": [
                            {"staff_id": 1, "system_idx": 1, "canonical_instrument": "Piano", "clef": "G2", "key_fifths": 0, "grand_staff_group": "g1", "status": "ok"},
                            {"staff_id": 2, "system_idx": 1, "canonical_instrument": "Piano", "clef": "F4", "key_fifths": 0, "grand_staff_group": "g1", "status": "ok"},
                        ],
                    }
                ],
            },
            "delete_false_positive_only_example": {
                "pages": [{"page_no": 1, "staves": [{"staff_id": 99, "status": "false_positive"}]}]
            },
        },
    }


def cmd_step2_apply(run_dir: Path, patch_input: str) -> dict[str, Any]:
    """Step 2b ($0): Apply Agent AI vision roster assignments, verify conflicts, and rebuild global tracks."""
    from app.score_roster import (
        _rebuild_page_post_verify_issues,
        _redraw_numbered_from_resolved,
        extract_conflict_summary,
        recompute_roster_global,
        rescue_missed_staff_in_band,
        skip_roster_review_issues,
        StaffAnchor,
    )

    rj_path = run_dir / "step2_roster.json"
    if not rj_path.is_file():
        raise FileNotFoundError(f"step2_roster.json not found in {run_dir}")
    roster = json.loads(rj_path.read_text(encoding="utf-8"))
    patch = _load_json_arg(patch_input)

    meta = roster.setdefault("metadata", {})
    p_meta = patch.get("metadata") if isinstance(patch, dict) else {}
    if not isinstance(p_meta, dict):
        p_meta = {}
    if isinstance(patch, dict):
        for k in ("title", "composer", "score_mode", "score_mode_evidence"):
            val_m = p_meta.get(k) if p_meta.get(k) not in (None, "") else patch.get(k)
            if val_m not in (None, ""):
                meta[k] = val_m
        if "uses_key_signatures" in p_meta:
            meta["uses_key_signatures"] = bool(p_meta["uses_key_signatures"])
        elif "uses_key_signatures" in patch:
            meta["uses_key_signatures"] = bool(patch["uses_key_signatures"])
    score_mode = str(meta.get("score_mode") or "transposing")
    uses_key_sigs = bool(meta.get("uses_key_signatures", True))

    pages_by_no = {int(p.get("page_no") or 0): p for p in (roster.get("pages") or [])}
    sole_pno = next(iter(pages_by_no.keys())) if len(pages_by_no) == 1 else 0

    # Accept canonical {"pages": [{"page_no": 6, "staves": [...]}]} AND flat {"staves": [{"page_no": 6, ...}]}
    # (or bare list of page/staff dicts) so agents never silently no-op Step 2!
    patch_pages: list[dict[str, Any]] = []
    if isinstance(patch, list):
        if patch and isinstance(patch[0], dict) and ("staves" in patch[0] or "excluded" in patch[0]):
            patch_pages = [x for x in patch if isinstance(x, dict)]
        elif patch and isinstance(patch[0], dict) and "staff_id" in patch[0]:
            _by_pno: dict[int, list[dict[str, Any]]] = {}
            for _st_f in patch:
                if isinstance(_st_f, dict):
                    _pn = int(_st_f.get("page_no") or sole_pno or 0)
                    _by_pno.setdefault(_pn, []).append(_st_f)
            patch_pages = [{"page_no": pn, "staves": sts} for pn, sts in sorted(_by_pno.items()) if pn > 0]
    elif isinstance(patch, dict):
        if isinstance(patch.get("pages"), list) and patch.get("pages"):
            patch_pages = [x for x in patch["pages"] if isinstance(x, dict)]
        elif isinstance(patch.get("staves"), list) and patch.get("staves"):
            _by_pno = {}
            for _st_f in patch["staves"]:
                if isinstance(_st_f, dict):
                    _pn = int(_st_f.get("page_no") or patch.get("page_no") or sole_pno or 0)
                    _by_pno.setdefault(_pn, []).append(_st_f)
            patch_pages = [{"page_no": pn, "staves": sts} for pn, sts in sorted(_by_pno.items()) if pn > 0]
        elif patch.get("page_no") is not None and isinstance(patch.get("resolved_staves"), list):
            patch_pages = [{"page_no": int(patch["page_no"]), "staves": patch["resolved_staves"]}]

    for pp in patch_pages:
        if pp.get("excluded") is not True and "staves" in pp and (
                not isinstance(pp["staves"], list) or not any(isinstance(st,dict) for st in pp["staves"])):
            return dict(ok=False, error="EMPTY_ROSTER", page_no=pp.get("page_no"),
                        message="Page preserved. Supply the complete roster, omit unchanged pages, or explicitly set excluded=true for a non-music page.",
                        proceed_to_step3=False, retry_without_consuming_pass=True)
    if isinstance(patch,list):
        patch = {"pages": patch_pages}
    applied_pages_count = 0
    applied_staves_count = 0
    for pp in patch_pages:
        if not isinstance(pp, dict):
            continue
        pno = int(pp.get("page_no") or sole_pno or 0)
        p_rec = pages_by_no.get(pno)
        if not p_rec:
            continue
        applied_pages_count += 1

        if pp.get("excluded") is True:
            p_rec["excluded"] = True
            p_rec["is_music_page"] = False
            p_rec["page_category"] = str(pp.get("page_category") or "non_music")
            p_rec["exclude_reason"] = str(pp.get("exclude_reason") or "Agent 视觉复核判定为非乐谱页")
            p_rec["resolved_staves"] = []
            p_rec["needs_human_check"] = False
            p_rec["conflict_issues"] = []
            p_rec["conflict_reasons"] = []
            _redraw_numbered_from_resolved(p_rec, run_dir)
            continue

        if pp.get("excluded") is False:
            p_rec["excluded"] = False
            p_rec["is_music_page"] = True
            p_rec["page_category"] = "music"
            p_rec["exclude_reason"] = ""

        if isinstance(pp.get("staves"), list):
            prior_apply_count = int((roster.get("metrics") or {}).get("agent_step2_apply_count") or 0)
            anc_by_id: dict[int, dict[str, Any]] = {}
            for a in (p_rec.get("local_anchors") or []):
                if isinstance(a, dict) and a.get("staff_id") is not None:
                    anc_by_id[int(a["staff_id"])] = a
            prev_by_id: dict[int, dict[str, Any]] = {}
            for s in (p_rec.get("resolved_staves") or []):
                if isinstance(s, dict) and s.get("staff_id") is not None:
                    prev_by_id[int(s["staff_id"])] = s
            # On Round 2+ (after Round 1 dropped false_positive staves and renumbered resolved_staves 1..N),
            # staff_ids in staves_brief & numbered images refer to `prev_by_id`, NOT pre-deletion `anc_by_id`!
            use_prev_id_space = bool(prev_by_id) and (
                prior_apply_count >= 1 or len(prev_by_id) != len(anc_by_id)
            )

            # Guard against partial false-positive-only delete patches accidentally wiping the entire page roster!
            _raw_st_dicts = [st for st in pp["staves"] if isinstance(st, dict)]
            _only_fp_delete = (
                bool(_raw_st_dicts)
                and bool(prev_by_id)
                and all(str(st.get("status") or "ok").strip() == "false_positive" for st in _raw_st_dicts)
            )
            if _only_fp_delete:
                _drop_sids = {int(st.get("staff_id") or 0) for st in _raw_st_dicts}
                new_resolved = [
                    dict(s)
                    for s in (p_rec.get("resolved_staves") or [])
                    if isinstance(s, dict) and int(s.get("staff_id") or 0) not in _drop_sids
                ]
            else:
                new_resolved: list[dict[str, Any]] = []
            for st in ([] if _only_fp_delete else pp["staves"]):
                if not isinstance(st, dict):
                    continue
                status = str(st.get("status") or "ok").strip()
                if status == "false_positive":
                    continue
                sid = int(st.get("staff_id") or 0)
                cand_anc = (prev_by_id.get(sid) or anc_by_id.get(sid) or {}) if use_prev_id_space else (anc_by_id.get(sid) or {})
                # If the agent dropped false-positive staves and renumbered staff_id 1..N while keeping
                # the real y0/y1 coordinates, match by (y0, y1) instead of blindly overwriting
                # geometry with a deleted staff_id's anchor!
                st_y0 = float(st["y0"]) if st.get("y0") is not None else None
                st_y1 = float(st["y1"]) if st.get("y1") is not None else None
                anc = cand_anc
                matched_orig_sid = sid
                if st_y0 is not None and st_y1 is not None:
                    _cand_ok = (
                        cand_anc.get("y0") is not None
                        and cand_anc.get("y1") is not None
                        and abs(float(cand_anc["y0"]) - st_y0) <= 15.0
                        and abs(float(cand_anc["y1"]) - st_y1) <= 15.0
                    )
                    if not _cand_ok:
                        best_a: dict[str, Any] | None = None
                        best_d = 1e9
                        search_pool = list(p_rec.get("resolved_staves") or []) + list(p_rec.get("local_anchors") or [])
                        for a_cand in search_pool:
                            if not isinstance(a_cand, dict) or a_cand.get("y0") is None or a_cand.get("y1") is None:
                                continue
                            d_y = abs(float(a_cand["y0"]) - st_y0) + abs(float(a_cand["y1"]) - st_y1)
                            if d_y < best_d and abs(float(a_cand["y0"]) - st_y0) <= 18.0 and abs(float(a_cand["y1"]) - st_y1) <= 18.0:
                                best_d = d_y
                                best_a = a_cand
                        if best_a is not None:
                            anc = best_a
                            matched_orig_sid = int(best_a.get("staff_id") or sid)
                        else:
                            anc = {}
                base = dict((prev_by_id.get(sid) if use_prev_id_space else None) or prev_by_id.get(matched_orig_sid) or anc or {})
                inst = str(st.get("canonical_instrument") or base.get("canonical_instrument") or "").strip()
                players = st.get("players")
                if not isinstance(players, list) or not players:
                    players = [inst] if inst else list(base.get("players") or [])
                tk = str(st.get("transposition_key") or base.get("transposition_key") or "C").strip() or "C"
                entry = {
                    **base,
                    "staff_id": sid,
                    "system_idx": int(st.get("system_idx") or base.get("system_idx") or anc.get("system_idx") or 1),
                    "y0": anc.get("y0", st_y0 if st_y0 is not None else base.get("y0")),
                    "y1": anc.get("y1", st_y1 if st_y1 is not None else base.get("y1")),
                    "x0": anc.get("x0", st.get("x0", base.get("x0"))),
                    "x1": anc.get("x1", st.get("x1", base.get("x1"))),
                    "sp": anc.get("sp", st.get("sp", base.get("sp"))),
                    "source": anc.get("source", base.get("source", "find_staves")),
                    "staff_lines": int(st.get("staff_lines") or anc.get("staff_lines") or base.get("staff_lines") or 5),
                    "staff_type": str(st.get("staff_type") or anc.get("staff_type") or base.get("staff_type") or "5-line"),
                    "status": status,
                    "raw_label": str(st.get("raw_label") if st.get("raw_label") is not None else base.get("raw_label", "")),
                    "label_missing_or_clipped": bool(st.get("label_missing_or_clipped", False)),
                    "canonical_instrument": inst,
                    "players": [str(x) for x in players if str(x).strip()],
                    "transposition_key": tk,
                    "ai_transposition_key": tk,
                    "user_transposition_key": tk,
                    "grand_staff_group": st.get("grand_staff_group", None),
                    "clef": str(st.get("clef") or base.get("clef") or "G2"),
                    "key_fifths": st.get("key_fifths") if "key_fifths" in st else base.get("key_fifths", 0),
                    "all_rest": bool(st.get("all_rest", False)),
                    "divisi_note": str(st.get("divisi_note") or ""),
                    "inline_changes": list(st.get("inline_changes") or []),
                }
                new_resolved.append(entry)

            # Optional missed staves rescue via local band detector
            missed_list = pp.get("missed_staves") or []
            if missed_list and p_rec.get("raw_image") and Path(p_rec["raw_image"]).is_file():
                anc_objs = [
                    StaffAnchor(
                        staff_id=int(a.get("staff_id") or i),
                        system_idx=int(a.get("system_idx") or 1),
                        y0=float(a.get("y0") or 0.0),
                        y1=float(a.get("y1") or 0.0),
                        x0=float(a.get("x0") or 0.0),
                        x1=float(a.get("x1") or 0.0),
                        sp=float(a.get("sp") or 10.0),
                        staff_type=str(a.get("staff_type") or "5-line"),
                        source=str(a.get("source") or "find_staves"),
                        staff_lines=int(a.get("staff_lines") or 5),
                    )
                    for i, a in enumerate(p_rec.get("local_anchors") or [], 1)
                ]
                for m_st in missed_list:
                    if not isinstance(m_st, dict):
                        continue
                    pos = str(m_st.get("position") or "")
                    exp_t = str(m_st.get("staff_type") or "auto")
                    resc = rescue_missed_staff_in_band(Path(p_rec["raw_image"]), anc_objs, p_rec.get("geom_meta") or {}, pos, expected_type=exp_t)
                    if resc is None and m_st.get("y0") is not None and m_st.get("y1") is not None:
                        # Explicit blind-spot coordinate fallback (e.g. tight 4-line TAB missed by OpenCV band scan)
                        gm_meta = p_rec.get("geom_meta") or {}
                        y0_f = float(m_st["y0"])
                        y1_f = float(m_st["y1"])
                        n_ln_f = int(m_st.get("staff_lines") or (4 if exp_t == "tab" else 5))
                        sp_f = (y1_f - y0_f) / max(1, n_ln_f - 1) if y1_f > y0_f else float(gm_meta.get("med_sp") or 10.0)
                        ref_x0 = float(m_st.get("x0") if m_st.get("x0") is not None else gm_meta.get("ref_x0") or 0.0)
                        ref_x1 = float(m_st.get("x1") if m_st.get("x1") is not None else gm_meta.get("ref_x1") or 0.0)
                        if ref_x1 <= ref_x0 and new_resolved:
                            ref_x0 = float(new_resolved[0].get("x0") or 0.0)
                            ref_x1 = float(new_resolved[0].get("x1") or 0.0)
                        resc = StaffAnchor(
                            staff_id=0,
                            system_idx=int(m_st.get("system_idx") or 1),
                            y0=y0_f,
                            y1=y1_f,
                            x0=ref_x0,
                            x1=ref_x1,
                            sp=sp_f,
                            staff_type=(exp_t if exp_t != "auto" else "5-line"),
                            source="ai_blind_spot_rescue",
                            staff_lines=n_ln_f,
                        )
                    if resc is not None:
                        inst = str(m_st.get("canonical_instrument") or "").strip()
                        tk = str(m_st.get("transposition_key") or "C").strip() or "C"
                        eff_st_type = str(m_st.get("staff_type") or resc.staff_type or "5-line")
                        if eff_st_type == "auto":
                            eff_st_type = str(resc.staff_type or "5-line")
                        eff_lines = int(m_st.get("staff_lines") or getattr(resc, "staff_lines", 5) or 5)
                        new_resolved.append({
                            "staff_id": len(new_resolved) + 1,
                            "system_idx": int(m_st.get("system_idx") or resc.system_idx),
                            "y0": resc.y0, "y1": resc.y1, "x0": resc.x0, "x1": resc.x1, "sp": resc.sp,
                            "source": resc.source or "ai_band_rescue",
                            "staff_lines": eff_lines,
                            "staff_type": eff_st_type,
                            "status": "rescued_missed",
                            "raw_label": str(m_st.get("raw_label") or ""),
                            "canonical_instrument": inst,
                            "players": list(m_st.get("players") or ([inst] if inst else [])),
                            "transposition_key": tk,
                            "ai_transposition_key": tk,
                            "user_transposition_key": tk,
                            "grand_staff_group": m_st.get("grand_staff_group", None),
                            "clef": str(m_st.get("clef") or ("TAB" if eff_st_type == "tab" else "G2")),
                            "key_fifths": m_st.get("key_fifths", 0),
                            "all_rest": bool(m_st.get("all_rest", False)),
                            "divisi_note": str(m_st.get("divisi_note") or ""),
                            "inline_changes": [],
                        })

            new_resolved.sort(key=lambda x: (int(x.get("system_idx", 1)), float(x.get("y0") if x.get("y0") is not None else 999999.0)))
            # Un-bridge systems that were falsely merged by a deleted inter-system false positive
            # (e.g. an 8va dashed line or hairpin between two piano systems deleted by the agent):
            # if the patch did not explicitly supply `system_idx` and staves were deleted, split any
            # intra-system gap that matches the page's inter-system gap (>=1.45x intra gap & >=0.75x inter gap).
            _patch_has_sys_idx = any(isinstance(st_p, dict) and st_p.get("system_idx") is not None for st_p in pp["staves"])
            if (not _patch_has_sys_idx) and len(new_resolved) < len(p_rec.get("local_anchors") or []) and len(new_resolved) >= 4:
                new_resolved.sort(key=lambda x: float(x.get("y0") if x.get("y0") is not None else 999999.0))
                _inter_gaps: list[float] = []
                _intra_gaps: list[float] = []
                for _gi in range(len(new_resolved) - 1):
                    _a_u, _a_d = new_resolved[_gi], new_resolved[_gi + 1]
                    if _a_u.get("y1") is None or _a_d.get("y0") is None:
                        continue
                    _g_px = float(_a_d["y0"]) - float(_a_u["y1"])
                    if int(_a_u.get("system_idx") or 1) != int(_a_d.get("system_idx") or 1):
                        _inter_gaps.append(_g_px)
                    else:
                        _intra_gaps.append(_g_px)
                if _inter_gaps and _intra_gaps:
                    _inter_gaps.sort()
                    _intra_gaps.sort()
                    _med_inter = _inter_gaps[len(_inter_gaps) // 2]
                    # Lower-half intra gap avoids contamination from the bridged inter-system gap itself
                    _med_intra = _intra_gaps[max(0, (len(_intra_gaps) - 1) // 3)]
                    _split_thr = max(_med_intra * 1.45, _med_inter * 0.78)
                    if _med_inter > _med_intra * 1.35:
                        _cur_sys = 1
                        new_resolved[0]["system_idx"] = 1
                        for _gi in range(1, len(new_resolved)):
                            _prev_s, _cur_s = new_resolved[_gi - 1], new_resolved[_gi]
                            _g_px = float(_cur_s.get("y0") or 0.0) - float(_prev_s.get("y1") or 0.0)
                            if _g_px >= _split_thr:
                                _cur_sys += 1
                            _cur_s["system_idx"] = _cur_sys
            for idx_new, st in enumerate(new_resolved, 1):
                st["staff_id"] = idx_new
            if not new_resolved and (prev_by_id or anc_by_id):
                return dict(ok=False, error="EMPTY_ROSTER", page_no=pno, proceed_to_step3=False,
                            message="Refusing to remove every staff. Use excluded=true for a non-music page.")
            p_rec["resolved_staves"] = new_resolved
            applied_staves_count += len(new_resolved)

        _redraw_numbered_from_resolved(p_rec, run_dir)
        reasons, issues = _rebuild_page_post_verify_issues(
            pno,
            p_rec,
            run_dir,
            score_mode,
            uses_key_sigs,
            mark_verified=bool(patch.get("mark_verified", False)),
        )
        p_rec["conflict_reasons"] = reasons
        p_rec["conflict_issues"] = issues
        p_rec["needs_human_check"] = bool(reasons or issues)

    if applied_pages_count == 0 and not (isinstance(patch, dict) and patch.get("skip_remaining_conflicts")):
        return {
            "ok": False,
            "error": "STEP2_PATCH_NO_PAGES_APPLIED",
            "message": (
                "step2_patch 未匹配到任何页面，step2_roster.json 未做任何修改！"
                f"可用 page_no={sorted(pages_by_no.keys())}；请使用 "
                '{"metadata":{"score_mode":"concert"},"pages":[{"page_no":<页码>,"staves":[...]}]} '
                '或顶层 {"staves":[{"page_no":<页码>,"staff_id":1,...}]} 格式重新提交。'
            ),
            "available_pages": sorted(pages_by_no.keys()),
            "step2_patch_schema_hint": {
                "metadata": {"score_mode": "concert", "uses_key_signatures": True},
                "pages": [
                    {
                        "page_no": (sorted(pages_by_no.keys())[0] if pages_by_no else 1),
                        "staves": [
                            {"staff_id": 1, "system_idx": 1, "canonical_instrument": "Piano", "clef": "G2", "key_fifths": 0, "grand_staff_group": "g1", "status": "ok"}
                        ],
                    }
                ],
            },
        }

    metrics_obj = roster.setdefault("metrics", {})
    apply_count = int(metrics_obj.get("agent_step2_apply_count") or 0) + 1
    metrics_obj["agent_step2_apply_count"] = apply_count

    roster = recompute_roster_global(roster, run_dir)
    csum_before = extract_conflict_summary(roster)
    auto_skipped = False
    # Hard anti-stall guard: Step 2 AI conflict verification runs AT MOST 1 pass (apply_count == 2);
    # on the 2nd pass (or if skip_remaining_conflicts is requested), any remaining conflicts are auto-skipped!
    if (int(csum_before.get("conflict_count") or 0) > 0) and (
        patch.get("skip_remaining_conflicts") or apply_count >= 2
    ):
        skip_roster_review_issues(roster, run_dir, skip_all=True)
        roster.setdefault("metrics", {})["agent_step2_apply_count"] = apply_count
        roster = recompute_roster_global(roster, run_dir)
        auto_skipped = True

    csum = extract_conflict_summary(roster)
    # Band-mode-only zero-false-positive hint: when an uncovered_ink_blind_spot sits directly below a
    # 5-line Guitar/Bass staff whose track already has a paired 5-line+TAB in another system, provide
    # the exact missed_staves rescue payload so the Agent rescues the missing 4/6-line TAB instead of skipping.
    band_tab_rescue_hints: list[dict[str, Any]] = []
    if bool(roster.get("band_extension")):
        tab_paired_tracks: dict[str, int] = {}
        for p_scan in (roster.get("pages") or []):
            if p_scan.get("excluded"):
                continue
            for st_scan in (p_scan.get("resolved_staves") or []):
                if str(st_scan.get("staff_type") or "").lower() == "tab" and st_scan.get("track_id"):
                    tab_paired_tracks[str(st_scan["track_id"])] = int(st_scan.get("staff_lines") or 6)
        if tab_paired_tracks:
            for p_scan in (roster.get("pages") or []):
                if p_scan.get("excluded"):
                    continue
                st_by_id = {int(s.get("staff_id") or 0): s for s in (p_scan.get("resolved_staves") or [])}
                for ci in (p_scan.get("conflict_issues") or []):
                    if not isinstance(ci, dict) or ci.get("kind") != "uncovered_ink_blind_spot":
                        continue
                    sids = ci.get("staff_ids") or []
                    if not sids:
                        continue
                    upper_st = st_by_id.get(int(sids[0]))
                    if not upper_st:
                        continue
                    tid = str(upper_st.get("track_id") or "")
                    if tid in tab_paired_tracks and str(upper_st.get("staff_type") or "").lower() != "tab" and not upper_st.get("grand_staff_group"):
                        pno_s = int(p_scan.get("page_no") or 1)
                        sys_s = int(upper_st.get("system_idx") or 1)
                        sid_u = int(upper_st.get("staff_id") or 1)
                        grp_id = f"TAB_{pno_s}_{sys_s}_{sid_u}"
                        band_tab_rescue_hints.append({
                            "page_no": pno_s,
                            "system_idx": sys_s,
                            "upper_staff_id": sid_u,
                            "position": str(ci.get("pos_label") or ""),
                            "y0": ci.get("y0"),
                            "y1": ci.get("y1"),
                            "suggested_grand_staff_group": grp_id,
                            "suggested_missed_staff": {
                                "position": str(ci.get("pos_label") or ""),
                                "system_idx": sys_s,
                                "y0": ci.get("y0"),
                                "y1": ci.get("y1"),
                                "staff_type": "tab",
                                "staff_lines": tab_paired_tracks[tid],
                                "clef": "TAB",
                                "key_fifths": 0,
                                "raw_label": str(upper_st.get("raw_label") or ""),
                                "canonical_instrument": str(upper_st.get("canonical_instrument") or ""),
                                "players": list(upper_st.get("players") or []),
                                "grand_staff_group": grp_id,
                            },
                            "message": (
                                f"P{pno_s} Sys {sys_s}: staff #{sid_u} ({upper_st.get('canonical_instrument')}) is paired with a "
                                f"{tab_paired_tracks[tid]}-line TAB on another system and has an uncovered_ink_blind_spot right below it; "
                                f"add suggested_missed_staff via missed_staves[] and set grand_staff_group='{grp_id}' on staff #{sid_u} instead of skipping."
                            ),
                        })

    tracks_brief = [
        {
            "track_id": t.get("track_id"),
            "name": t.get("name"),
            "max_staves": t.get("max_staves"),
            "family": t.get("family"),
        }
        for t in (roster.get("tracks") or [])
    ]
    rem_conflicts = int(csum.get("conflict_count") or 0)
    active_pages_after = [
        p for p in (roster.get("pages") or [])
        if not p.get("excluded") and (p.get("resolved_staves") or [])
    ]
    all_non_music = len(active_pages_after) == 0
    return {
        "ok": True,
        "run_dir": str(run_dir),
        "apply_round": apply_count,
        "active_pages": len(active_pages_after),
        "all_non_music": all_non_music,
        "should_stop": all_non_music,
        "stop_reason": (
            "All pages are non-sheet-music or contain zero valid staves. STOP immediately and do NOT run Steps 3-5."
            if all_non_music else ""
        ),
        "tracks": tracks_brief,
        "conflict_count": rem_conflicts,
        "total_issue_count": int(csum.get("total_issue_count") or 0),
        "needs_verify": bool((not all_non_music) and rem_conflicts > 0 and apply_count < 2),
        "auto_skipped_remaining": auto_skipped,
        "proceed_to_step3": bool((not all_non_music) and (rem_conflicts == 0 or apply_count >= 2)),
        "conflicts": csum.get("conflicts") or [],
        "issue_groups": csum.get("issue_groups") or [],
        "band_tab_rescue_hints": band_tab_rescue_hints,
    }


def cmd_step3_slice(run_dir: Path) -> dict[str, Any]:
    """Step 3a ($0): Run Step 3 cropping & barline detection and report all crop doubts / barline suspects."""
    from app.score_cropper import run_step3_cropping

    rj_path = run_dir / "step2_roster.json"
    if not rj_path.is_file():
        raise FileNotFoundError(f"step2_roster.json not found in {run_dir}")
    roster = json.loads(rj_path.read_text(encoding="utf-8"))
    active_pages = [
        p for p in (roster.get("pages") or [])
        if not p.get("excluded") and (p.get("resolved_staves") or [])
    ]
    if not active_pages:
        return {
            "ok": False,
            "run_dir": str(run_dir),
            "all_non_music": True,
            "should_stop": True,
            "needs_triage": False,
            "proceed_to_step4": False,
            "stop_reason": "No sheet-music pages to slice (all pages excluded or empty). STOP immediately and inform the user.",
        }
    layout = run_step3_cropping(roster, run_dir, skip_missing_coords=True)
    return _summarize_step3_triage(run_dir, layout)


def cmd_step3_fix(run_dir: Path, patch_input: str) -> dict[str, Any]:
    """Step 3b ($0): Apply Agent AI corrections for Step 3 crop doubts / barline suspects (single-pass anti-stall)."""
    from app.score_cropper import (
        apply_step3_barline_override,
        apply_step3_unit_override,
        skip_step3_review,
    )

    patch = _load_json_arg(patch_input)
    layout_path = run_dir / "step3_page_layout.json"
    if not layout_path.is_file():
        raise FileNotFoundError(f"step3_page_layout.json not found in {run_dir}; run step3-slice first")
    layout = json.loads(layout_path.read_text(encoding="utf-8"))

    example = {"barline_overrides":[{"page_no":1,"systems_xs":{"1":[20,350,710]}}]}
    if not isinstance(patch, dict) or not any(patch.get(k) for k in
            ("barline_overrides","pages","unit_overrides","skip_false_positives","skip_all_remaining")):
        return dict(ok=False, proceed_to_step4=False, error="EMPTY_OR_UNKNOWN_PATCH", example=example,
                    retry_without_consuming_pass=True)
    applied_unit_overrides = 0
    applied_barline_overrides = 0
    ignored_barline_entries: list[dict[str, Any]] = []
    barline_entries: list[dict[str, Any]] = []
    for bo in (patch.get("barline_overrides") or []):
        if isinstance(bo, dict):
            barline_entries.append(bo)
        else:
            ignored_barline_entries.append(dict(entry=bo, reason="Expected a barline object"))
    # Also accept intuitive {"pages":[{"page_no":3,"systems":[{"system_idx":3,"barline_xs":[...]}]}]} format
    for pg in (patch.get("pages") or []):
        if not isinstance(pg, dict) or pg.get("page_no") is None:
            continue
        sys_map: dict[str, list[float]] = {}
        raw_sxs = pg.get("systems_xs")
        if isinstance(raw_sxs, dict):
            for k_s, v_s in raw_sxs.items():
                if isinstance(v_s, list):
                    k_clean = re.sub(r"^[sS]", "", str(k_s).strip())
                    sys_map[k_clean] = v_s
        for sy_p in (pg.get("systems") or []):
            if not isinstance(sy_p, dict):
                continue
            s_id = sy_p.get("system_idx") or sy_p.get("system")
            bxs = sy_p.get("barline_xs") or sy_p.get("barlines") or sy_p.get("xs")
            if s_id is not None and isinstance(bxs, list):
                sys_map[re.sub(r"^[sS]", "", str(s_id).strip())] = bxs
            elif s_id is not None and (sy_p.get("action") or sy_p.get("add_xs") or sy_p.get("add_x_ratios") or sy_p.get("remove_xs")):
                inc_entry = dict(sy_p)
                inc_entry["page_no"] = int(pg["page_no"])
                barline_entries.append(inc_entry)
        if sys_map:
            barline_entries.append({
                "page_no": int(pg["page_no"]),
                "systems_xs": sys_map,
                "reset": bool(pg.get("reset", False)),
            })

    def _resolve_x_ratio_to_px(
        x_ratio: float,
        sy_obj: dict[str, Any],
        page_obj: dict[str, Any],
    ) -> float:
        """Convert normalized x_ratio in (0, 1) to pixel X, automatically checking both
        system-span ratio (x0 + r*(x1-x0)) and page-width ratio (r*page_w) against vertical barline ink."""
        r = max(0.0, min(1.0, float(x_ratio)))
        cur_xs = [float(v) for v in (sy_obj.get("barline_xs") or [])]
        pw = float(page_obj.get("width") or 2000.0)
        x0 = cur_xs[0] if len(cur_xs) >= 2 else 0.0
        x1 = cur_xs[-1] if len(cur_xs) >= 2 else pw
        cand_sys = x0 + r * (x1 - x0)
        cand_page = r * pw
        if abs(cand_sys - cand_page) < 8.0:
            return cand_sys
        raw_fname = str(page_obj.get("raw_file") or f"page_{int(page_obj.get('page_no') or 1):03d}.png")
        raw_p = run_dir / "pages_raw" / raw_fname
        if raw_p.is_file():
            try:
                import numpy as np
                from PIL import Image
                gray = np.asarray(Image.open(raw_p).convert("L"), dtype=np.uint8)
                ph_i, pw_i = gray.shape[:2]
                sy0 = max(0, int(round(float(sy_obj.get("y0") or 0.0))))
                sy1 = min(ph_i, int(round(float(sy_obj.get("y1") or 0.0))))
                if sy1 > sy0 + 20:
                    band = (gray[sy0:sy1, :] < 185).astype(np.uint8)
                    def _best_ink(cx: float) -> float:
                        c0 = int(round(cx))
                        lo = max(1, c0 - 45)
                        hi = min(pw_i - 2, c0 + 45)
                        if hi <= lo:
                            return 0.0
                        win = band[:, lo - 1 : hi + 2]
                        col_hit = np.maximum(np.maximum(win[:, :-2], win[:, 1:-1]), win[:, 2:])
                        return float(col_hit.mean(axis=0).max())
                    ink_sys = _best_ink(cand_sys)
                    ink_page = _best_ink(cand_page)
                    if ink_page >= 0.55 and ink_page > ink_sys + 0.12:
                        return cand_page
            except Exception:
                pass
        return cand_sys

    # Group incremental per-page barline edits so multiple add/remove entries on the same page accumulate cleanly
    pending_page_overrides: dict[int, dict[str, list[float]]] = {}
    reset_pages: set[int] = set()
    page_lookup = {int(p.get("page_no") or 0): p for p in (layout.get("pages") or []) if isinstance(p, dict)}

    for bo in barline_entries:
        if bo.get("page_no") is None:
            ignored_barline_entries.append({"entry": bo, "reason": "missing page_no"})
            continue
        pno = int(bo["page_no"])
        if bool(bo.get("reset", False)):
            reset_pages.add(pno)
            continue
        pg_obj = page_lookup.get(pno)
        sys_by_idx = {
            str(sy.get("system_idx")): sy
            for sy in ((pg_obj or {}).get("systems") or [])
            if isinstance(sy, dict)
        }
        p_map = pending_page_overrides.setdefault(pno, {})
        matched_any = False

        raw_sxs = bo.get("systems_xs")
        if isinstance(raw_sxs, dict):
            for k_s, v_s in raw_sxs.items():
                if isinstance(v_s, list):
                    p_map[re.sub(r"^[sS]", "", str(k_s).strip())] = [float(x) for x in v_s]
                    matched_any = True
        for sy_p in (bo.get("systems") or []):
            if isinstance(sy_p, dict):
                s_id = sy_p.get("system_idx") or sy_p.get("system")
                bxs = sy_p.get("barline_xs") or sy_p.get("barlines") or sy_p.get("xs")
                if s_id is not None and isinstance(bxs, list):
                    p_map[re.sub(r"^[sS]", "", str(s_id).strip())] = [float(x) for x in bxs]
                    matched_any = True

        # Support flat single-system full barline_xs OR incremental action ("add"/"remove"/"delete"/"move") + x / x_ratio
        flat_sid = bo.get("system_idx") if bo.get("system_idx") is not None else bo.get("system")
        if flat_sid is not None:
            sid_key = re.sub(r"^[sS]", "", str(flat_sid).strip())
            flat_bxs = bo.get("barline_xs") or bo.get("barlines") or bo.get("xs")
            if isinstance(flat_bxs, list):
                p_map[sid_key] = [float(x) for x in flat_bxs]
                matched_any = True
            else:
                sy_obj = sys_by_idx.get(sid_key)
                if sy_obj is not None and pg_obj is not None:
                    cur_xs = list(p_map.get(sid_key) or [float(v) for v in (sy_obj.get("barline_xs") or [])])
                    act = str(bo.get("action") or "").strip().lower()
                    add_vals: list[float] = []
                    rem_vals: list[float] = []

                    def _to_px(raw_x: Any = None, raw_ratio: Any = None) -> float | None:
                        if raw_x is not None:
                            vx = float(raw_x)
                            if 0.0 < vx < 1.0:
                                return _resolve_x_ratio_to_px(vx, sy_obj, pg_obj)
                            return vx
                        if raw_ratio is not None:
                            return _resolve_x_ratio_to_px(float(raw_ratio), sy_obj, pg_obj)
                        return None

                    if act in ("add", "insert", "split"):
                        px_v = _to_px(bo.get("x") if bo.get("x") is not None else bo.get("x_px"), bo.get("x_ratio"))
                        if px_v is not None:
                            add_vals.append(px_v)
                    elif act in ("remove", "delete", "merge"):
                        px_v = _to_px(bo.get("x") if bo.get("x") is not None else bo.get("x_px"), bo.get("x_ratio"))
                        if px_v is not None:
                            rem_vals.append(px_v)
                    elif act in ("move", "shift"):
                        px_from = _to_px(bo.get("from_x"), bo.get("from_x_ratio"))
                        px_to = _to_px(bo.get("to_x") if bo.get("to_x") is not None else bo.get("x"), bo.get("to_x_ratio") if bo.get("to_x_ratio") is not None else bo.get("x_ratio"))
                        if px_from is not None and px_to is not None:
                            rem_vals.append(px_from)
                            add_vals.append(px_to)

                    for ax in (bo.get("add_xs") or []):
                        px_v = _to_px(ax, None)
                        if px_v is not None:
                            add_vals.append(px_v)
                    for ar in (bo.get("add_x_ratios") or []):
                        px_v = _to_px(None, ar)
                        if px_v is not None:
                            add_vals.append(px_v)
                    for rx in (bo.get("remove_xs") or []):
                        px_v = _to_px(rx, None)
                        if px_v is not None:
                            rem_vals.append(px_v)
                    for rr in (bo.get("remove_x_ratios") or []):
                        px_v = _to_px(None, rr)
                        if px_v is not None:
                            rem_vals.append(px_v)

                    for rv in rem_vals:
                        if len(cur_xs) > 2:
                            inner = cur_xs[1:-1]
                            best_i = min(range(len(inner)), key=lambda i: abs(inner[i] - rv))
                            if abs(inner[best_i] - rv) <= 80.0:
                                cur_xs.pop(best_i + 1)
                                matched_any = True
                    for av in add_vals:
                        if not any(abs(ex - av) < 18.0 for ex in cur_xs):
                            cur_xs.append(av)
                        matched_any = True
                    if matched_any:
                        p_map[sid_key] = sorted(cur_xs)

        if not matched_any:
            ignored_barline_entries.append({
                "entry": bo,
                "reason": "unrecognized barline_overrides format (use systems_xs, barline_xs, or system_idx + action:'add'/'remove' + x/x_ratio)",
            })

    import math
    invalid = list(ignored_barline_entries)
    for page, overrides in pending_page_overrides.items():
        pg = page_lookup.get(page) or {}
        known = {str(sy.get("system_idx")) for sy in pg.get("systems", [])}
        for system, xs in overrides.items():
            if (system not in known or len(xs)<2 or any(not math.isfinite(x) or x<0 or x>float(pg.get("width") or math.inf) for x in xs)
                    or any(a>=b for a,b in zip(xs,xs[1:]))):
                invalid.append(dict(page_no=page, system_idx=system, reason="Unknown system or invalid ordered boundary coordinates"))
    if (invalid or reset_pages-set(page_lookup) or
            (not barline_entries and (patch.get("pages") or patch.get("barline_overrides")))):
        return dict(ok=False, proceed_to_step4=False, applied_barline_overrides=0, ignored_barline_entries=invalid,
                    error="INVALID_BARLINE_PATCH", example=example, retry_without_consuming_pass=True)
    for uo in (patch.get("unit_overrides") or []):
        if not isinstance(uo, dict):
            continue
        layout = apply_step3_unit_override(
            run_dir,
            int(uo["page_no"]),
            int(uo["unit_idx"]),
            c_top=uo.get("c_top"),
            c_bot=uo.get("c_bot"),
            ops=uo.get("ops"),
            reset=bool(uo.get("reset", False)),
        )
        applied_unit_overrides += 1
    for pno in sorted(reset_pages):
        layout = apply_step3_barline_override(run_dir, pno, systems_xs=None, reset=True, source="ai")
        applied_barline_overrides += 1
    for pno, norm_sxs in sorted(pending_page_overrides.items()):
        if not norm_sxs:
            continue
        layout = apply_step3_barline_override(
            run_dir,
            pno,
            systems_xs=norm_sxs,
            reset=False,
            source="ai",
        )
        applied_barline_overrides += len(norm_sxs)
    applied_skip_false_positives = 0
    for sp in (patch.get("skip_false_positives") or []):
        if not isinstance(sp, dict):
            continue
        layout = skip_step3_review(
            run_dir,
            skip_all=False,
            page_no=int(sp["page_no"]) if sp.get("page_no") is not None else None,
            unit_idx=int(sp["unit_idx"]) if sp.get("unit_idx") is not None else None,
            skip_barline_suspect=bool(sp.get("skip_barline_suspect", False)),
        )
        applied_skip_false_positives += 1

    if patch.get("skip_all_remaining"):
        layout = skip_step3_review(run_dir, skip_all=True, skip_barline_suspect=True)
    layout = layout.get("layout", layout)
    auto_skipped = bool(patch.get("skip_all_remaining"))
    if layout.get("layout_run_id") and (applied_barline_overrides or applied_unit_overrides
                                        or applied_skip_false_positives or auto_skipped):
        import uuid
        layout["layout_run_id"] = uuid.uuid4().hex[:16]
        atomic_write_json(layout_path, layout)
    out = _summarize_step3_triage(run_dir, layout)
    out["needs_triage"] = False if auto_skipped else out["needs_triage"]
    out["auto_skipped_remaining"] = auto_skipped
    out["applied_unit_overrides"] = applied_unit_overrides
    out["applied_barline_overrides"] = applied_barline_overrides
    out["applied_skip_false_positives"] = applied_skip_false_positives
    out["applied_overrides_count"] = (
        applied_unit_overrides + applied_barline_overrides + applied_skip_false_positives
    )
    if ignored_barline_entries:
        out["ignored_barline_entries"] = ignored_barline_entries
    out["proceed_to_step4"] = not any(
        sy.get("barline_suspect") and not (sy.get("barline_ai_edited") or sy.get("barline_user_edited"))
        for pg in layout.get("pages", []) for sy in pg.get("systems", []))
    if not out["proceed_to_step4"]:
        out["next_action"] = "Check remaining boxes on the grid. Only if they are correct pass --ignore-barline-suspect to prepare."
    out["requires_prepare"] = True
    return out



def build_agent_full_pipeline_prompt(
    pdf_hint: str = "",
    pages: str = "",
    enable_band: bool = False,
    enable_contemporary: bool = False,
    profile: str = "standard",
    lang: str | None = None,
) -> str:
    """Universal English end-to-end AI-Assisted (Steps 1->5) prompt for desktop Agents with NO external API key."""
    from app.i18n import get_lang_meta

    lmeta = get_lang_meta(lang)
    reply_lang_line = (
        f" Write your final summary report to the user in {lmeta['english_name']} ({lmeta['native_name']})."
    )
    prof_low = str(profile or "").strip().lower()
    prof = prof_low if prof_low in ("standard", "precision", "workbuddy") else "standard"
    py_exe = PROJECT_ROOT / "runtime" / "python" / "python.exe"
    py_cmd = str(py_exe) if py_exe.is_file() else sys.executable
    raw_hint = str(pdf_hint or "").strip()
    if not raw_hint:
        pdf_arg = '"<REPLACE_WITH_FULL_PATH_TO_SCORE_PDF_OR_IMAGE>"'
    elif ("\\" in raw_hint or "/" in raw_hint) or Path(raw_hint).is_file():
        pdf_arg = f'"{raw_hint}"'
    else:
        pdf_arg = f'"<REPLACE_WITH_FULL_PATH_TO: {raw_hint}>"'
    pg_flag = f' --pages "{pages.strip()}"' if str(pages or "").strip() else ""
    band_flag = " --band" if enable_band else ""
    contemp_flag = " --contemporary" if enable_contemporary else ""

    if prof == "workbuddy":
        skill_path = PROJECT_ROOT / "agent_skill" / "notelens-workbuddy" / "SKILL.md"
        read_skill_path = PROJECT_ROOT / "app" / "step4_omr" / "prompts" / "step4_read_skill_precision.md"
        band_note_zh = (
            " 若 `band_tab_rescue_hints` 非空（吉他/贝斯 4 线或 6 线 TAB 漏检），按提示写入 `missed_staves[]` 并与上方五线谱配对 `grand_staff_group`。"
            if enable_band
            else ""
        )
        wb_web_rule = (
            "禁止联网搜本曲原谱/MIDI或按作曲家风格猜音（现代技法模式已开启：遇到不认识的特殊现代记号/奏法允许每种最多联网查 1 次标准 MusicXML 4.0 / SMuFL 定义，并按单窗提示词里的当代字段如实转录）"
            if enable_contemporary
            else "禁止联网搜谱"
        )
        return _execution_rules(py_cmd) + (
            f"请严格按 **NoteLens 零外部 API 全流程（第 1→5 步 · 国产/弱模型高精度微距模式，适配 WorkBuddy / Qoder / 千问 / DeepSeek / 混元 / Trae / Cursor）** 转录乐谱。\n"
            f"**只机械执行下方 5 步，禁止任何自由发挥、禁止向用户要 API Key、{wb_web_rule}、禁止写自定义 Python/PIL 脚本、禁止读项目 `.py` 源码：**\n\n"
            f"【运行环境】\n"
            f"- 项目根目录：`{PROJECT_ROOT}`\n"
            f"- 便携 Python：`\"{py_cmd}\"`（环境变量 `PYTHONUTF8=1`、`PYTHONPATH={PROJECT_ROOT}{os.pathsep}{_COPISTERIA_SRC}`）\n"
            f"- 技能与速查卡：`{skill_path}` 与 `{read_skill_path}`\n\n"
            f"【硬性防卡死与看图红线】\n"
            f"- **无看图能力立即停机**：首次开图若工具只返回路径/占位文本而无真实图像像素，立刻停止并告知用户切换带视觉能力的客户端。\n"
            f"- **非乐谱立即停机**：若输入文件不是乐谱（如普通照片、纯文字文档、空白页），立刻停止并告知用户。\n"
            f"- **音位锁定、快慢分流与防循环红线**：Step 2 冲突复核最多 1 轮（直接看 `numbered_image`/`left_strip_image`，禁反复 `vision_crop` 耗步数）；Step 3 纠错最多 1 轮；Step 4 严格串行每次处理 1 窗（必看 `view_image_path` + 全部 `macro_views` 微距图；标有 `✅ 底稿已恰好满拍` 且无超/欠拍告警的干净窗走快车道看图快检后 1 次过，把精修时间留给 `⚠️ 骨架超/欠拍` 疑难窗），**常规五线谱直接锁定保留 Copista 底稿的音名与八度、只加不删不乱改，专心审校升降号（`#`/`b`/`bb`/`♮`）、中途换谱号、32分符杠与连音 `tuplet`、同音延音线 `ties`（勿写成 `slurs`）、琶音 `arpeggiate` 与演奏法；严禁跨目录复制历史 `agent_windows/*.json`，严禁以时间紧为由写 PowerShell/Python 循环批量 `save` 或跳看图**；硬报错（节拍/漏音/音位漂移/漏重降）单窗最多 `save` 3 次，返回 `stop_retrying: true` 立刻推进下一窗；`review-sheet` 最多跑 1 次。\n\n"
            f"【标准 5 步执行流】\n"
            f"1. **Step 2a 渲染页图与本地谱表几何（$0）**：若 `{pdf_arg}` 为占位符请先问用户要本地 PDF/图片路径；否则运行：\n"
            f'   `"{py_cmd}" -X utf8 -m app.agent_step4_cli step2-prepare {pdf_arg}{pg_flag}{band_flag}{contemp_flag}`\n'
            f"   记下 `run_dir` 与 `pages`；若 `all_non_music` / `should_stop` 为 `true`，看 1 张图确认非乐谱后立刻停机。\n"
            f"2. **Step 2b 盘点乐器声部名册（最多 1 轮冲突复核）**：看活跃页的 `numbered_image`（需要时看 `left_strip_image`），识别每条谱表的英文标准乐器名（如 `Piano`、`Violin`、`Bb Clarinet`；钢琴双手同系统设相同 `grand_staff_group: \"piano_1\"`）、`transposition_key`、`clef`、`key_fifths`、`score_mode`（`concert`/`transposing`），写紧凑 JSON 并运行：\n"
            f'   `"{py_cmd}" -X utf8 -m app.agent_step4_cli step2-apply --run-dir "<run_dir>" "<run_dir>\\step2_patch.json"`\n'
            f"   若 `needs_verify` 为 `true` 仅复核 1 次并再运行 1 次 `step2-apply`，核实活动页数，禁止提交空 staves。分清替代谱行与提示音。{band_note_zh}\n"
            f"3. **Step 3 切片与最多 1 轮纠错**：运行：\n"
            f'   `"{py_cmd}" -X utf8 -m app.agent_step4_cli step3-slice --run-dir "<run_dir>"`\n'
            f'   逐行看网格图核对小节数、疑似符干和小字替代谱行，误切时写补丁（小节线纠偏格式：`{{"barline_overrides":[{{"page_no":3,"systems_xs":{{"3":[左边界,...,右边界]}}}}]}}`）并运行 1 次 `step3-fix --run-dir "<run_dir>" "<run_dir>\\step3_patch.json"`，核对 ok、applied_barline_overrides 和 bar_counts。格式错误可更正一次，仅在看图确认余下均为误报后加 --ignore-barline-suspect。\n'
            f"4. **Step 4 微距识谱（`--profile workbuddy`）**：\n"
            f"   - 读 1 遍 `{skill_path}` 与 `{read_skill_path}`，然后运行：\n"
            f'     `"{py_cmd}" -X utf8 -m app.agent_step4_cli prepare --run-dir "<run_dir>" --profile workbuddy{pg_flag}`\n'
            f"   - 读 `manifest.json`，先看 `vision_probe_window.view_image_path` 完成阶段 0 看图验真。\n"
            f"   - **锁定整页拍号（仅运行 1 次 `set-meters`）**：结合 `meter_candidates` 与 `meter_strips` 纵向对照图确认每小节拍号（青色 `high` 采纳多数票并看图无矛盾、灰色 `carry` 沿用前一小节、橙色 `visual_check` 看图实读、紫色 `cadenza?` 核对原图若确为无小节线自由华彩则锁为 `\"unmeasured\"`），写入 `<run_dir>/step4_omr/agent_tasks\\_tmp_meters.json` 并运行 1 次：\n"
            f'     `"{py_cmd}" -X utf8 -m app.agent_step4_cli set-meters --run-dir "<run_dir>" "<run_dir>/step4_omr/agent_tasks\\_tmp_meters.json"`\n'
            f"   - **逐窗串行精读**（跳过 `out_path` 已存在的自动休止窗；每次只处理 1 窗）：读 `prompt_path`（含锁定拍号、分声部 `↑/↓` 与 `~tie` 底稿、高密小节可编辑 JSON 骨架、连音算术参考与雷达）→ 看主图 `view_image_path` 与全部 `macro_views`（已避开符杠按拍切分的高清放大图，超拍窗已附带 C 档放大图）→ 在底稿骨架上原地修正错音/重降 `bb`(`flat-flat`)/重升 `×`(`double-sharp`)/连音 `tuplet`/小倚音 `grace:true`/共用符头反向符干低音声部，补全 `slurs`/`ties`/力度/颤音 `trill-mark`/延长号 `fermata`/法语词，跨谱表符杠归入同一 `voice` 用 `staff:1/2` 区分（**`8va`/`8vb` 八度虚线统一留到下一步 `spanner-apply` 对照 R2 标尺写入，单窗勿盲猜端点或把 `2 Ped.` 错写成 `15mb`**）→ 单行紧凑 JSON 写入 `_tmp_win.json` 并运行：\n"
            f'     `"{py_cmd}" -X utf8 -m app.agent_step4_cli save --run-dir "<run_dir>" --agent workbuddy-weak <unit_key> <window_file> "<run_dir>/step4_omr/agent_tasks\\_tmp_win.json"`\n'
            f"     若 `stop_retrying` 为 `false`（尤其遇到 `HARD_FIX` 漏音/重降打回），必须打开返回的 `macro_views_for_fix` 微距图把漏删的底稿真音与记号补齐重存；看到 `stop_retrying: true` 立刻下一窗（硬修最多 3 次保存，不写长汇报）。全部完成后跑 1 次 `review-sheet --run-dir \"<run_dir>\"`，对标记漏音/拍数异常的窗口利用开放的 1 次定向补救额度修完重存。\n"
            f"   - **打包补扫跨小节演奏法、发夹线与八度线（常规 1 轮，遇 `needs_spanner_retry: true` 必须补跑第 2 轮，不动已有音高与拍数）**：运行 `\"{py_cmd}\" -X utf8 -m app.agent_step4_cli spanner-prepare --run-dir \"<run_dir>\"{pg_flag}`，读取 `spanner_manifest.json` 并依次查看 R2 `plates[]`（顶部 `RH#`/底部 `LH#` 0 起始标尺）、`corridor_d_sheets[]` 与 `micro_zoom_sheets[]`，把渐强 `<`(crescendo)/渐弱 `>`(diminuendo) 发夹线、全部 `8va`/`8vb`（按 `octave_checklist` 与 R2 标尺精确对齐）、跨小节大圆滑线/延音线、纯文字演奏法(`pizz.`/`arco`/速度表情词)、踏板/颤音/保持音/微距变音修正合并写成 `_tmp_spanner_patch.json` 并运行：\n"
            f'     `"{py_cmd}" -X utf8 -m app.agent_step4_cli spanner-apply --run-dir "<run_dir>" "<run_dir>/step4_omr/agent_tasks/_tmp_spanner_patch.json"`\n'
            f"     若返回 `needs_spanner_retry: true`，**必须**按返回的 `octave_endpoint_mismatches`/`unverified_*`/`dense_bars_missing_slurs` 补看对应图并补跑第 2 轮 `spanner-apply`（上限 2 轮，不得跳过，否则 `compile` 会拦截）。\n"
            f"5. **Step 5 编译并自动同步到网页端看谱试听**：运行 `status --run-dir \"<run_dir>\"` 确认 `pending_windows == 0`，完成 marks-review 后运行：\n"
            f'   `"{py_cmd}" -X utf8 -m app.agent_step4_cli compile --run-dir "<run_dir>" --agent workbuddy-weak{pg_flag}`\n'
            f"   汇报锁定拍号表、节拍匹配率、DTD 校验、`web_ui_sync` 同步状态与导出 `.musicxml` / 分谱 ZIP 路径（自动推送至 http://127.0.0.1:8000 第 5 步）。{reply_lang_line}"
        )

    if prof == "precision":
        skill_path = PROJECT_ROOT / "agent_skill" / "omr-step4-precision" / "SKILL.md"
        read_skill_path = PROJECT_ROOT / "app" / "step4_omr" / "prompts" / "step4_read_skill_precision.md"
        profile_label = "Weak-Model High-Precision Profile (1-2 bar zoomed windows)"
        sub_rule = (
            "if pending windows `<= 4`, process directly; if `5-12`, spawn **2-3 parallel subagents** (3-4 windows each) if supported (otherwise run sequentially); "
            "if `> 12`, optionally spawn **3-5 parallel subagents** (4-6 windows each, relay batches until done). **NEVER spawn a review-only subagent.**"
        )
    else:
        skill_path = PROJECT_ROOT / "agent_skill" / "omr-step4-high" / "SKILL.md"
        read_skill_path = PROJECT_ROOT / "app" / "step4_omr" / "prompts" / "step4_read_skill.md"
        profile_label = "Strong-Model Standard High Profile (4-5 bar windows, Short-Batch Relay Parallelism)"
        sub_rule = (
            "if pending windows `<= 3`, process directly; if `4-8`, spawn **2-3 parallel subagents** (disjoint units/pages) if supported (otherwise run sequentially); "
            "if `9-20`, optionally spawn **3-5 parallel subagents** (`<= 6` windows each); "
            "if `> 20`, optionally keep **4-6 concurrent parallel subagents** running in **short relay batches of 8-10 windows per subagent** "
            "(NEVER assign `> 12` windows to one subagent — accumulating 40-100+ high-res images in one subagent context slows later turns 4-5x; "
            "when a wave finishes, immediately launch the next disjoint 8-10 window wave until `pending_windows == 0`). **NEVER spawn a review-only subagent.**"
        )

    band_rescue_note = (
        " **Band TAB Blind-Spot Rescue**: if `band_tab_rescue_hints` is non-empty (a Guitar/Bass 4-line or 6-line TAB was missed below a 5-line staff), "
        "add its `suggested_missed_staff` inside `missed_staves[]` AND set the matching `grand_staff_group` on the upper 5-line staff instead of skipping!"
        if enable_band
        else ""
    )

    full_web_rule = (
        "- **Contemporary / Extended Notation Mode ON**: NEVER search this piece's score/MIDI or guess notes from composer style; "
        "you may run AT MOST 1 web lookup per unfamiliar contemporary symbol/technique (or 1 lookup for the piece's general instrumentation/extended-technique legend) solely to verify its MusicXML 4.0 / SMuFL meaning. All notes and markings must be visibly present on the local engraved images."
        if enable_contemporary
        else "- NEVER call `WebSearch`, `WebFetch`, or any internet/browser tool (100% of instruments and notes must come from the local engraved images)."
    )

    return _execution_rules(py_cmd) + (
        f"Run the complete **NoteLens End-to-End AI-Assisted Sheet Music Transcription Pipeline (Steps 1→5, 100% Zero External API Key — Desktop Agent Vision Mode)** "
        f"using YOUR OWN built-in multimodal vision to execute every AI decision inside the local CLI ({profile_label}).\n"
        f"**Follow ONLY the exact 5 steps below mechanically — ZERO improvisation, ZERO API calls, NEVER stall in loops:**\n\n"
        f"[STRICTLY FORBIDDEN & ANTI-STALL GUARANTEES]\n"
        f"- **ZERO API KEY**: The user has NO external LLM API configured. NEVER ask for an API key or call any external LLM endpoint; all local geometry, slicing, verification, and MusicXML synthesis run via local CLI while YOU act as the vision AI.\n"
        f"- **BLIND-CLIENT / NO-VISION EARLY STOP**: Before making ANY visual judgment in Step 2b/3/4, check the very first image returned by your image viewer tool. If the tool returns ONLY a file path, blob ID, metadata stub, or placeholder text without visible image pixels — or if your active model lacks native image vision — **STOP IMMEDIATELY**. Do NOT proceed to Step 2b/3/4/5, NEVER guess instruments, corridor decisions, or notes from filenames or musical memory, and tell the user this desktop client cannot view score images (recommend switching to a multimodal vision client or using API mode in NoteLens).\n"
        f"- **NON-SHEET-MUSIC EARLY STOP**: If the user's input file is NOT sheet music (e.g., regular photo, app/game screenshot, plain text document, table, cover/preface only, blank page, or lyrics/chords without printed music staves), **STOP IMMEDIATELY** — do NOT invent instruments, do NOT run Steps 3/4/5, and briefly tell the user what the file actually is and ask for a sheet-music PDF/image.\n"
        "AT MOST 1 PASS of routine conflict review. A rejected patch does not consume a pass. Correct its format once. Allow one targeted layout recovery on new evidence. Never loop on unchanged input.\n"
        f"{full_web_rule}\n"
        f"- NEVER write custom Python/PIL cropping or validation scripts, NEVER edit or inspect `.py` source files under `{PROJECT_ROOT}`, and NEVER run `ls`/`grep` to explore directories.\n"
        f"- Step 4 parallel subagent policy: {sub_rule}\n\n"
        f"[ONLY ALLOWED 5 STEPS]\n"
        f"1. **Step 2a — Render numbered pages & local staff geometry ($0)**: If `{pdf_arg}` is a placeholder, ask the user ONLY for the local PDF/image path first. Otherwise run from `{PROJECT_ROOT}` with `PYTHONUTF8=1` and `PYTHONPATH={PROJECT_ROOT}{os.pathsep}{_COPISTERIA_SRC}`:\n"
        f'   `"{py_cmd}" -X utf8 -m app.agent_step4_cli step2-prepare {pdf_arg}{pg_flag}{band_flag}{contemp_flag}`\n'
        f"   Record `run_dir` and `pages`. **Early-stop check**: if `all_non_music` / `should_stop` is `true` (`active_pages == 0`), glance at 1 rendered image (`raw_image` or `numbered_image`) to confirm — if it is indeed NOT sheet music, **STOP IMMEDIATELY** and inform the user (do NOT continue to Steps 2b–5).\n"
        f"2. **Step 2b — Desktop Agent AI Roster + Single-Pass AI Conflict Verification**:\n"
        f"   - View `numbered_image` (and `left_strip_image` when needed) of the active pages with your built-in image viewer. **Non-music visual gate**: if ALL viewed pages are NOT sheet music (even if horizontal lines fooled local detection), **STOP IMMEDIATELY** — do NOT call `step3-slice`/`prepare`/`compile`; tell the user the file is not sheet music and exit.\n"
        f"   - Otherwise identify canonical English instrument names (e.g., `Voice`, `Piano`, `Violin`, `Bb Clarinet`), exact `grand_staff_group` for 2-staff keyboard/harp parts (set BOTH RH and LH piano staves in each system to `\"grand_staff_group\":\"piano_1\"` and `\"canonical_instrument\":\"Piano\"`), `transposition_key`, `clef`, `key_fifths`, `score_mode` (`concert`/`transposing`), and mark individual non-music pages `\"excluded\":true` or false-positive lines `\"status\":\"false_positive\"`.\n"
        f"   - Write a compact JSON file (`{{\"metadata\":{{\"title\":\"...\",\"composer\":\"...\",\"score_mode\":\"concert\",\"uses_key_signatures\":true}},\"pages\":[{{\"page_no\":1,\"staves\":[{{\"staff_id\":1,\"system_idx\":1,\"canonical_instrument\":\"Voice\",\"transposition_key\":\"C\",\"clef\":\"G2\",\"key_fifths\":0,\"grand_staff_group\":null}},...]}}]}}`) and apply it:\n"
        f'     `"{py_cmd}" -X utf8 -m app.agent_step4_cli step2-apply --run-dir "<run_dir>" <step2_patch.json>`\n'
        f"   - If `should_stop` / `all_non_music` is `true`, **STOP IMMEDIATELY** and inform the user.\n"
        f"   - Verify flagged pages once with step2-apply. Never submit empty staves. Confirm active page counts before slicing. Check for optional small ossia above a matching main staff and keep the alternative out of the linear part. Report any omission. Preserve cues.{band_rescue_note}\n"
        f"3. **Step 3 — Slice & Single-Pass AI Error Correction (MAX 1 PASS)**:\n"
        f'   Run: `"{py_cmd}" -X utf8 -m app.agent_step4_cli step3-slice --run-dir "<run_dir>"`\n'
        "   - Count bars in every grid_image, inspect visual_checks, ghost_image and detail_image. Check stems, double lines and wide boxes. For discrepancies use step3-fix with full boundaries in page pixels. Example format " '{"barline_overrides":[{"page_no":1,"systems_xs":{"1":[20,360,700]}}]}\n'
        f'     `"{py_cmd}" -X utf8 -m app.agent_step4_cli step3-fix --run-dir "<run_dir>" <step3_patch.json>`\n'
        "   - Check ok, applied_barline_overrides, new bar_counts and proceed_to_step4. If the remaining flags are confirmed false positives only, prepare with --ignore-barline-suspect. Never ignore a real merged bar.\n"
        f"4. **Step 4 — Prepare & Parallel Multi-Subagent OMR**:\n"
        f"   - Read `{skill_path}` and `{read_skill_path}` in full, then run:\n"
        f'     `"{py_cmd}" -X utf8 -m app.agent_step4_cli prepare --run-dir "<run_dir>" --profile {prof}{pg_flag}`\n'
        f"   - Read `manifest_path`. Follow the Step 4 parallel subagent policy above (give each parallel subagent a disjoint slice of `manifest.json` windows, the spec paths, and the exact `save` command).\n"
        f"   - Inside EVERY worker (main or subagent), process **strictly 1 window at a time** (view `prompt_path`, `zoom_clean_path`, `anchored_path` -> write compact single-line JSON -> immediately run `save`; NEVER batch-open all images upfront and NEVER abort mid-run):\n"
        f'     `"{py_cmd}" -X utf8 -m app.agent_step4_cli save --run-dir "<run_dir>" <unit_key> <window_file> <tmp_json_path>`\n'
        f"   - Critical notation rules: MusicXML `8va` MUST use `\"shift_type\":\"down\"`, `8vb` uses `\"shift_type\":\"up\"`, end hook uses `\"stop\"` (close inside the window when the dashed hook ends, or set `exit_state.octave_shift` if it genuinely continues); NEVER invent an unprinted time signature (e.g. `5/4`, `6/4`) to absorb miscounted subdivisions — recount in the printed meter; guitar/bass rhythmic slash strums with no printed fret digits set `\"notehead\":\"slash\"` and OMIT `string`/`fret`. If `needs_fix` flags a real issue, re-check `zoom_clean_path` and re-save (max 2 retries per window; resolve first_required_retry and first_quality_repair before compiling; if a minor warning remains after retrying, keep best transcription and move on).\n"
        f"5. **Step 5 — Compile & Auto-Sync into Web Software (Tab 5 Preview & Playback)**:\n"
        f"   - Run `status --run-dir \"<run_dir>\"` to confirm `pending_windows == 0`, then finish the required marks-review and run:\n"
        f'     `"{py_cmd}" -X utf8 -m app.agent_step4_cli compile --run-dir "<run_dir>"{pg_flag}`\n'
        f"   - `compile` requests synchronization of eligible Step 5 MusicXML into the running local web app (`http://127.0.0.1:8000` Tab 5) so the user can view the engraved score and listen immediately. Check `web_ui_sync.synced` in the JSON output and report beat exact rate, DTD violations, `integrity_audit`, Step 2/3 single-pass AI notes, `web_ui_sync` status, and exported MusicXML / Parts ZIP paths.{reply_lang_line}"
    )


def cmd_spanner_prepare(
    run_dir: Path,
    *,
    pages: str | None = None,
    mode: str = "auto",
) -> dict[str, Any]:
    """Post-Step-4b 100%-coverage packed spanner & expression sweep preparation (never mutates notes).
    Covers ALL active note-bearing units without Copista filtering so text techniques (pizz./arco/tempo/
    fingering diagrams), outer cross-bar slurs, and hairpins are never dropped by detector blind spots.
    Automatically packs 4-5 single-staff orchestral staves per <=920x920px sheet (<=12 single staves/page ->
    half-line overlapping 4-per-sheet; >12 -> full-line 5-per-sheet) and uses half-system plates for grand staves."""
    _, _, jobs = load_step4_jobs(run_dir, pages=pages or None)
    if not jobs:
        raise RuntimeError(f"No Step 3 units found in {run_dir}")
    s4a = _load_s4a(run_dir)
    u4a_by_uk = {u["unit_key"]: u for u in (s4a.get("units") or []) if u.get("unit_key")}
    win_out_dir = run_dir / "step4_omr" / "agent_windows"
    span_dir = run_dir / "step4_omr" / "workbuddy_spanners"
    task_dir = run_dir / "step4_omr" / "agent_tasks"
    task_dir.mkdir(parents=True, exist_ok=True)
    # Reset stale spanner_apply_state.json whenever spanner-prepare is freshly invoked
    _stale_sa = task_dir / "spanner_apply_state.json"
    if _stale_sa.is_file():
        try:
            _stale_sa.unlink()
        except Exception:
            pass

    # Index already-saved measures by (unit_key, global_m), merging fine-grained per-staff focus sub-windows!
    saved_by_uk_m: dict[tuple[str, int], dict[str, Any]] = {}
    if win_out_dir.is_dir():
        for wf in sorted(win_out_dir.glob("*.json")):
            try:
                doc = json.loads(wf.read_text(encoding="utf-8"))
            except Exception:
                continue
            uk_w = str(doc.get("unit_key") or "")
            fs_w = doc.get("focus_staff")
            for mc in (doc.get("measures") or []):
                if isinstance(mc, dict) and mc.get("global_m") is not None:
                    key_m = (uk_w, int(mc["global_m"]))
                    if fs_w is not None and key_m in saved_by_uk_m:
                        prev_m = saved_by_uk_m[key_m]
                        merged_m = dict(prev_m)
                        merged_m["voices"] = list(prev_m.get("voices") or []) + list(mc.get("voices") or [])
                        merged_m["header_directions"] = list(prev_m.get("header_directions") or []) + list(mc.get("header_directions") or [])
                        merged_m["directions"] = list(prev_m.get("directions") or []) + list(mc.get("directions") or [])
                        saved_by_uk_m[key_m] = merged_m
                    else:
                        saved_by_uk_m[key_m] = mc

    active_jobs: list[Any] = []
    unit_meta_by_uk: dict[str, dict[str, Any]] = {}
    hairpins_by_uk: dict[str, list[dict[str, Any]]] = {}
    octaves_by_uk: dict[str, list[dict[str, Any]]] = {}
    dynamics_by_uk: dict[str, list[dict[str, Any]]] = {}
    curves_by_uk: dict[str, list[dict[str, Any]]] = {}
    words_by_uk: dict[str, list[dict[str, Any]]] = {}
    note_ticks_by_uk: dict[str, list[tuple[float, int]]] = {}
    rh_ticks_by_uk: dict[str, list[tuple[float, int]]] = {}
    lh_ticks_by_uk: dict[str, list[tuple[float, int]]] = {}

    def _get_voice_onset_groups(
        j_obj: Any,
        gms_list: list[int],
        saved_map: dict[tuple[str, int], dict[str, Any]],
    ) -> dict[int, list[dict[str, Any]]]:
        """Build per-voice sequential onset list across all measures of a unit for accurate slur/tie matching."""
        out_v: dict[int, list[dict[str, Any]]] = {}
        for gm_x in gms_list:
            mc_x = saved_map.get((j_obj.unit_key, gm_x))
            if not mc_x:
                continue
            for v_x in (mc_x.get("voices") or []):
                if not isinstance(v_x, dict):
                    continue
                vid_x = int(v_x.get("voice") or 1)
                st_x = int(v_x.get("default_staff") or 1)
                seq_v = out_v.setdefault(vid_x, [])
                n_idx_bar = 0
                cur_grp: list[dict[str, Any]] | None = None
                for ev_x in (v_x.get("events") or []):
                    if not isinstance(ev_x, dict):
                        continue
                    k_x = str(ev_x.get("kind") or "note").lower()
                    if k_x != "note":
                        cur_grp = None
                        continue
                    if ev_x.get("chord") and cur_grp is not None:
                        cur_grp.append(ev_x)
                    else:
                        cur_grp = [ev_x]
                        seq_v.append({
                            "gm": gm_x,
                            "voice": vid_x,
                            "staff": st_x,
                            "idx": n_idx_bar,
                            "grace": bool(ev_x.get("grace")),
                            "events": cur_grp,
                        })
                        n_idx_bar += 1
        return out_v

    def _pitch_diatonic_rank(p_str: str) -> float | None:
        s = str(p_str or "").strip()
        if not s:
            return None
        _step_map = {"C": 0, "D": 1, "E": 2, "F": 3, "G": 4, "A": 5, "B": 6}
        st_ch = s[0].upper()
        if st_ch not in _step_map:
            return None
        digits = "".join(ch for ch in s[1:] if ch.isdigit())
        if not digits:
            return None
        return float(int(digits) * 7 + _step_map[st_ch])

    def _map_x_clean_to_saved_note(
        j_obj: Any,
        x_clean: float,
        u4a_doc: dict[str, Any],
        saved_map: dict[tuple[str, int], dict[str, Any]],
        *,
        concavity: str = "",
        cy_clean: float | None = None,
        exclude_voices: set[int] | None = None,
    ) -> tuple[int, int, int, int]:
        """Map a pixel x (and optional concavity/cy_clean) to (global_m, voice_id, note_idx, staff).
        Uses Step 3's concavity rule (arch_up ⌒ -> upper voice, bowl_down ◡ -> lower voice) and vertical
        staff ownership on multi-voice or grand-staff measures."""
        x_page = x_clean + float(j_obj.clean_bbox_px[0])
        m_boxes = list(j_obj.measure_boxes or [])
        best_mi = 0
        best_dist = 1e18
        for mi, (mx0, mx1) in enumerate(m_boxes):
            if mx0 <= x_page <= mx1:
                best_mi = mi
                best_dist = 0.0
                break
            d = min(abs(x_page - mx0), abs(x_page - mx1))
            if d < best_dist:
                best_dist = d
                best_mi = mi
        gm_hit = int(j_obj.global_m_start) + best_mi
        mx0, mx1 = m_boxes[best_mi] if best_mi < len(m_boxes) else (x_page, x_page + 100.0)
        mc_hit = saved_map.get((j_obj.unit_key, gm_hit))
        if not mc_hit:
            return gm_hit, 1, 0, 1

        # Determine preferred staff on grand-staff units using cy_clean
        pref_staff: int | None = None
        if cy_clean is not None and len(getattr(j_obj, "staves", None) or []) >= 2:
            y0_box = float(j_obj.clean_bbox_px[1])
            best_st_i, best_st_d = 1, 1e18
            for st_obj in j_obj.staves:
                ym_s = 0.5 * (float(st_obj.y0) + float(st_obj.y1)) - y0_box
                ds = abs(float(cy_clean) - ym_s)
                if ds < best_st_d:
                    best_st_d = ds
                    best_st_i = int(st_obj.staff_local_idx)
            pref_staff = best_st_i

        # Collect all note-bearing voices in this measure
        v_cands: list[tuple[dict[str, Any], list[dict[str, Any]], int, float]] = []
        for v in (mc_hit.get("voices") or []):
            if not isinstance(v, dict):
                continue
            ne = [
                ev for ev in (v.get("events") or [])
                if isinstance(ev, dict) and str(ev.get("kind") or "note").lower() == "note" and not ev.get("chord")
            ]
            if not ne:
                continue
            st_i = int(v.get("default_staff") or 1)
            ranks = [rk for ev in ne for rk in (_pitch_diatonic_rank(str(ev.get("pitch") or "")),) if rk is not None]
            avg_rk = (sum(ranks) / len(ranks)) if ranks else 35.0
            v_cands.append((v, ne, st_i, avg_rk))
        if not v_cands:
            return gm_hit, 1, 0, 1

        pool = [
            vc for vc in v_cands
            if (pref_staff is None or vc[2] == pref_staff)
            and (not exclude_voices or int(vc[0].get("voice") or 1) not in exclude_voices)
        ] or [vc for vc in v_cands if pref_staff is None or vc[2] == pref_staff] or v_cands
        if len(pool) >= 2 and (concavity in ("arch_up", "bowl_down") or cy_clean is not None):
            want_upper: bool | None = None
            if concavity == "arch_up":
                want_upper = True
            elif concavity == "bowl_down":
                want_upper = False
            elif cy_clean is not None and getattr(j_obj, "staves", None):
                st_ref = next((s for s in j_obj.staves if int(s.staff_local_idx) == (pref_staff or 1)), j_obj.staves[0])
                ym_ref = 0.5 * (float(st_ref.y0) + float(st_ref.y1)) - float(j_obj.clean_bbox_px[1])
                want_upper = float(cy_clean) <= ym_ref
            if want_upper is True:
                best_v, best_notes, st_v, _ = max(pool, key=lambda vc: (vc[3], -int(vc[0].get("voice") or 1), len(vc[1])))
            elif want_upper is False:
                best_v, best_notes, st_v, _ = min(pool, key=lambda vc: (vc[3], -len(vc[1])))
            else:
                best_v, best_notes, st_v, _ = max(pool, key=lambda vc: len(vc[1]))
        else:
            best_v, best_notes, st_v, _ = max(pool, key=lambda vc: len(vc[1]))

        vid = int(best_v.get("voice") or 1)
        # Prefer Copista anchor cx_clean mapping when onset count matches saved note count on this staff
        m4a = next((m for m in (u4a_doc.get("measures") or []) if int(m.get("global_m") or 0) == gm_hit), None)
        anc_cxs: list[float] = []
        if m4a:
            for a in (m4a.get("anchors") or []):
                if (
                    a.get("kind") == "note"
                    and not a.get("chord")
                    and int(a.get("staff") or 1) == st_v
                    and isinstance(a.get("cx_clean"), (int, float))
                ):
                    if not anc_cxs or abs(float(a["cx_clean"]) - anc_cxs[-1]) > 5.0:
                        anc_cxs.append(float(a["cx_clean"]))
        if len(anc_cxs) == len(best_notes):
            n_idx = min(range(len(anc_cxs)), key=lambda i: abs(anc_cxs[i] - x_clean))
        else:
            frac = max(0.0, min(1.0, (x_page - mx0) / max(1.0, mx1 - mx0)))
            n_idx = int(round(frac * (len(best_notes) - 1)))
        return gm_hit, vid, max(0, min(len(best_notes) - 1, n_idx)), st_v

    for j in jobs:
        u4a = u4a_by_uk.get(j.unit_key) or {}
        den_by_m = {
            int(m.get("global_m") or 0): (m.get("density") or {})
            for m in (u4a.get("measures") or [])
            if m.get("global_m") is not None
        }
        gms_u = list(range(j.global_m_start, j.global_m_end + 1))
        has_notes = False
        bar_index_lines: list[str] = []
        gap_notes: list[str] = []

        for gm in gms_u:
            mc = saved_by_uk_m.get((j.unit_key, gm))
            if not mc:
                continue
            d4a = den_by_m.get(gm) or {}
            v_summaries: list[str] = []
            w_slurs = 0
            w_wedges = 0
            w_dyns = 0
            w_trills = 0
            for dk in ("header_directions", "directions"):
                for dr in (mc.get(dk) or []):
                    if not isinstance(dr, dict):
                        continue
                    dt = str(dr.get("type") or "").lower()
                    if dt == "wedge":
                        w_wedges += 1
                    elif dt == "dynamics":
                        w_dyns += 1
            for v in (mc.get("voices") or []):
                if not isinstance(v, dict):
                    continue
                vid = int(v.get("voice") or 1)
                st = int(v.get("default_staff") or 1)
                toks: list[str] = []
                n_idx = 0
                for ev in (v.get("events") or []):
                    if not isinstance(ev, dict):
                        continue
                    for dk in ("directions_before", "directions_after", "directions"):
                        for dr in (ev.get(dk) or []):
                            if isinstance(dr, dict):
                                dt = str(dr.get("type") or "").lower()
                                if dt == "wedge":
                                    w_wedges += 1
                                elif dt == "dynamics":
                                    w_dyns += 1
                    for sl in (ev.get("slurs") or []):
                        if (isinstance(sl, dict) and sl.get("type") == "start") or (isinstance(sl, str) and sl.strip().lower() == "start"):
                            w_slurs += 1
                    if ev.get("trill") or any("trill" in str(x).lower() for x in (ev.get("ornaments") or []) + (ev.get("articulations") or [])):
                        w_trills += 1
                    k = str(ev.get("kind") or "note").lower()
                    if k != "note" or ev.get("chord"):
                        continue
                    has_notes = True
                    p_lbl = str(ev.get("pitch") or ev.get("drum_piece") or ev.get("unpitched_display") or "?")
                    gr_p = "gr:" if ev.get("grace") else ""
                    toks.append(f"{n_idx}:{gr_p}{p_lbl}")
                    n_idx += 1
                if toks:
                    v_summaries.append(f"v{vid}(s{st})[" + " ".join(toks) + "]")
            if v_summaries:
                bar_index_lines.append(f"M{gm}: " + " | ".join(v_summaries))
            det_ex = int(d4a.get("det_expr_count") or 0)
            det_cv = int(d4a.get("det_curve_count") or 0)
            if det_ex >= 1 and w_wedges == 0:
                gap_notes.append(f"M{gm}(当前wedges=0,dyns={w_dyns},trills={w_trills};底稿检出表情/发夹~{det_ex})")
            elif det_cv >= 3 and w_slurs == 0:
                gap_notes.append(f"M{gm}(当前slurs=0;底稿检出连线~{det_cv})")

        if not has_notes:
            continue

        # Collect all Copista YOLOv7 curve boxes (slurs & ties) across this unit and classify geometric concavity
        # using Step 3's `_classify_slur_concavity` (via classify_curve_box_concavity) so we can:
        #   1) Reject neighbor-staff bleed-through curves (wrong opening direction outside corridor)
        #   2) Disambiguate above-staff hairpins vs slurs using 2D vertical+horizontal overlap
        #   3) Route multi-voice slurs/ties accurately (arch_up ⌒ -> v1 upper, bowl_down ◡ -> v2 lower)
        from app.step4_omr.copista_draft import classify_curve_box_concavity
        import numpy as _np
        from PIL import Image as _PILImage

        avg_sp_j = max(6.0, sum(st.sp for st in j.staves) / max(1, len(j.staves))) if j.staves else 9.0
        st_y0_c = (float(j.staves[0].y0) - float(j.clean_bbox_px[1])) if j.staves else 0.0
        st_y1_c = (float(j.staves[-1].y1) - float(j.clean_bbox_px[1])) if j.staves else 120.0
        clean_gray_j = None
        if j.clean_path and Path(j.clean_path).is_file():
            try:
                clean_gray_j = _np.asarray(_PILImage.open(j.clean_path).convert("L"), dtype=_np.uint8)
            except Exception:
                clean_gray_j = None

        raw_curve_boxes: list[dict[str, Any]] = []
        for gm_d, d4a_d in den_by_m.items():
            for cb in (d4a_d.get("det_curve_boxes") or []):
                if not isinstance(cb, dict):
                    continue
                cx0_b = float(cb.get("x0_clean") or 0.0)
                cy0_b = float(cb.get("y0_clean") or 0.0)
                cx1_b = float(cb.get("x1_clean") or 0.0)
                cy1_b = float(cb.get("y1_clean") or 0.0)
                if cx1_b <= cx0_b + 12.0 or float(cb.get("conf") or 0.0) < 0.25:
                    continue
                cy_cv = 0.5 * (cy0_b + cy1_b)
                # Corridor ownership gate: reject curves sitting far outside this unit's vertical corridor
                if cy_cv < st_y0_c - 4.8 * avg_sp_j or cy_cv > st_y1_c + 4.8 * avg_sp_j:
                    continue
                conc = str(cb.get("concavity") or "")
                if not conc and clean_gray_j is not None:
                    conc = classify_curve_box_concavity(clean_gray_j, cx0_b, cy0_b, cx1_b, cy1_b, avg_sp_j)
                # Step 3 concavity neighbor-bleed rejection:
                # bowl_down (◡, opens UP) sitting clearly ABOVE our staff belongs to the upper neighbor staff!
                # arch_up   (⌒, opens DOWN) sitting clearly BELOW our staff belongs to the lower neighbor staff!
                if cy_cv < st_y0_c - 1.2 * avg_sp_j and conc == "bowl_down":
                    continue
                if cy_cv > st_y1_c + 1.2 * avg_sp_j and conc == "arch_up":
                    continue
                if not any(
                    abs(cx0_b - float(rc["x0_clean"])) <= 10.0
                    and abs(cx1_b - float(rc["x1_clean"])) <= 10.0
                    and abs(cy0_b - float(rc["y0_clean"])) <= 10.0
                    for rc in raw_curve_boxes
                ):
                    raw_curve_boxes.append({**cb, "concavity": conc})
        raw_curve_boxes.sort(key=lambda b: (float(b.get("x0_clean") or 0.0), -float(b.get("conf") or 0.0)))

        # Run zero-cost horizontal dashed-bracket radar for 8va / 8vb lines (Emerald O#:8va / O#:8vb)
        # Run BEFORE hairpin filtering so any above-staff Hough hairpin pairing an 8va line with a slur below it is suppressed!
        raw_octs = detect_corridor_octave_lines_for_job(j)

        # Run 2D corridor hairpin radar (+ merge any low-conf Copista hairpin boxes) for visual overlay & manifest hints
        raw_hps = detect_corridor_hairpins_for_job(j)
        if raw_octs and raw_hps:
            _no_oct_hps: list[dict[str, Any]] = []
            for rh in raw_hps:
                if rh.get("side") == "above" and rh.get("source") == "pixel_2d":
                    hx0, hx1 = float(rh.get("x0") or 0.0), float(rh.get("x1") or 0.0)
                    hy0, hy1 = float(rh.get("y0") or 0.0), float(rh.get("y1") or 0.0)
                    hw = max(1.0, hx1 - hx0)
                    hits_oct = False
                    for oc_r in raw_octs:
                        if oc_r.get("side") != "above":
                            continue
                        ox0, ox1 = float(oc_r.get("x0") or 0.0), float(oc_r.get("x1") or 0.0)
                        oy0, oy1 = float(oc_r.get("y0") or 0.0), float(oc_r.get("y1") or 0.0)
                        x_ov = min(hx1, ox1) - max(hx0, ox0)
                        if x_ov >= 0.45 * min(hw, max(1.0, ox1 - ox0)):
                            # Suppress hairpin sitting on or directly trapped under the 8va dashed line (within 2.6*sp)
                            if hy0 <= oy1 + 2.6 * avg_sp_j and hy1 >= oy0 - 1.0 * avg_sp_j:
                                hits_oct = True
                                break
                    if hits_oct:
                        continue
                _no_oct_hps.append(rh)
            raw_hps = _no_oct_hps
        # Suppress false above-staff 2D hairpin hits ONLY when they overlap a Copista curve box in 2D (BOTH X and Y!),
        # so a real above-staff hairpin printed higher above a slur is 100% preserved!
        if raw_curve_boxes and raw_hps:
            filtered_hps: list[dict[str, Any]] = []
            for rh in raw_hps:
                if rh.get("side") in ("above", "between") and rh.get("source") == "pixel_2d":
                    hx0, hx1 = float(rh.get("x0") or 0.0), float(rh.get("x1") or 0.0)
                    _st_y0_src = float(rh.get("staff_y0_src") if rh.get("staff_y0_src") is not None else st_y0_c)
                    hy0_c = float(rh.get("y0") or 0.0) - _st_y0_src + st_y0_c
                    hy1_c = float(rh.get("y1") or 0.0) - _st_y0_src + st_y0_c
                    hw = max(1.0, hx1 - hx0)
                    hh = max(1.0, hy1_c - hy0_c)
                    hcy_c = 0.5 * (hy0_c + hy1_c)
                    is_slur_arc = False
                    for rcb in raw_curve_boxes:
                        if float(rcb.get("conf") or 0.0) < 0.25:
                            continue
                        cx0_c, cx1_c = float(rcb["x0_clean"]), float(rcb["x1_clean"])
                        cy0_c, cy1_c = float(rcb["y0_clean"]), float(rcb["y1_clean"])
                        x_ov = min(hx1, cx1_c) - max(hx0, cx0_c)
                        if x_ov < 0.55 * min(hw, max(1.0, cx1_c - cx0_c)):
                            continue
                        y_ov = min(hy1_c, cy1_c) - max(hy0_c, cy0_c)
                        ch_c = max(1.0, cy1_c - cy0_c)
                        ccy_c = 0.5 * (cy0_c + cy1_c)
                        if y_ov >= 0.25 * min(hh, ch_c) or abs(hcy_c - ccy_c) <= 1.2 * avg_sp_j:
                            is_slur_arc = True
                            break
                    if is_slur_arc:
                        continue
                filtered_hps.append(rh)
            raw_hps = filtered_hps
        for gm_d, d4a_d in den_by_m.items():
            for cb in (d4a_d.get("det_hairpin_boxes") or []):
                if not isinstance(cb, dict):
                    continue
                cx0_b = float(cb.get("x0_clean") or 0.0)
                cx1_b = float(cb.get("x1_clean") or 0.0)
                if cx1_b <= cx0_b + 20.0:
                    continue
                if not any(
                    (min(cx1_b, float(rh["x1"])) - max(cx0_b, float(rh["x0"]))) >= 0.35 * min(cx1_b - cx0_b, float(rh["x1"] - rh["x0"]))
                    for rh in raw_hps
                ):
                    raw_hps.append({
                        "side": "below",
                        "type": str(cb.get("type") or "crescendo"),
                        "x0": int(round(cx0_b)),
                        "y0": -1,
                        "x1": int(round(cx1_b)),
                        "y1": -1,
                        "source": "copista_lowconf",
                    })
        raw_hps.sort(key=lambda b: float(b.get("x0") or 0))
        hp_cands_meta: list[dict[str, Any]] = []
        hp_draw_list: list[dict[str, Any]] = []
        for idx_hp, hp in enumerate(raw_hps, start=1):
            wid = f"W{idx_hp}"
            _raw_side = str(hp.get("side") or "below").strip().lower()
            _hp_side = "above" if _raw_side == "above" else "below"
            _hp_cy = 0.0 if _raw_side in ("above", "between") else 9999.0
            sm_h, sv_h, si_h, st_h = _map_x_clean_to_saved_note(j, float(hp["x0"]), u4a, saved_by_uk_m, cy_clean=_hp_cy)
            em_h, ev_h, ei_h, _ = _map_x_clean_to_saved_note(j, float(hp["x1"]), u4a, saved_by_uk_m, cy_clean=_hp_cy)
            if sm_h == em_h and ei_h < si_h:
                si_h, ei_h = ei_h, si_h
            if _raw_side == "between":
                _hp_staff = 1
            elif _raw_side == "above":
                _hp_staff = 1
            else:
                _hp_staff = int(len(j.staves)) if len(j.staves) >= 2 else st_h
            # Guard against wide pixel_2d hairpins collapsing to 0-length (e.g. M6 v6#0->v6#0 on a sustained whole/half voice):
            # re-anchor onto the active rhythm voice with the most primary notes on that staff!
            _sp_hp = max(6.0, float(getattr(j, "sp", 10.0) or 10.0))
            if (
                str(hp.get("source") or "pixel_2d") == "pixel_2d"
                and (float(hp["x1"]) - float(hp["x0"])) >= 8.0 * _sp_hp
                and sm_h == em_h
                and si_h == ei_h
            ):
                _mc_hp = saved_by_uk_m.get((j.unit_key, sm_h))
                if isinstance(_mc_hp, dict):
                    _best_v_hp = None
                    _best_n_hp = 0
                    for _vv_hp in (_mc_hp.get("voices") or []):
                        if not isinstance(_vv_hp, dict):
                            continue
                        _vid_hp = int(_vv_hp.get("voice") or 1)
                        _vst_hp = int(_vv_hp.get("default_staff") or (2 if _vid_hp >= 5 else 1))
                        if _vst_hp != _hp_staff:
                            continue
                        _n_prim = sum(
                            1 for _ee in (_vv_hp.get("events") or [])
                            if isinstance(_ee, dict) and _ee.get("kind") == "note" and not _ee.get("chord") and not _ee.get("grace")
                        )
                        if _n_prim > _best_n_hp:
                            _best_n_hp = _n_prim
                            _best_v_hp = _vid_hp
                    if _best_v_hp is not None and _best_n_hp >= 2:
                        _mi_hp = int(sm_h) - int(j.global_m_start)
                        if 0 <= _mi_hp < len(j.measure_boxes):
                            _bx0_h = float(j.measure_boxes[_mi_hp][0]) - float(j.clean_bbox_px[0])
                            _bx1_h = float(j.measure_boxes[_mi_hp][1]) - float(j.clean_bbox_px[0])
                            _bw_h = max(1.0, _bx1_h - _bx0_h)
                            _f0_h = max(0.0, min(0.95, (float(hp["x0"]) - _bx0_h) / _bw_h))
                            _f1_h = max(_f0_h + 0.05, min(1.0, (float(hp["x1"]) - _bx0_h) / _bw_h))
                            sv_h = ev_h = _best_v_hp
                            si_h = max(0, min(_best_n_hp - 2, int(round(_f0_h * (_best_n_hp - 1)))))
                            ei_h = max(si_h + 1, min(_best_n_hp - 1, int(round(_f1_h * (_best_n_hp - 1)))))
            hp_rec = {
                "id": wid,
                "unit_key": j.unit_key,
                "type": str(hp.get("type") or "crescendo"),
                "start_m": sm_h,
                "start_voice": sv_h,
                "start_idx": si_h,
                "stop_m": em_h,
                "stop_voice": ev_h,
                "stop_idx": ei_h,
                "staff": _hp_staff,
                "side": _raw_side,
                "placement": _hp_side,
                "source": str(hp.get("source") or "pixel_2d"),
            }
            hp_cands_meta.append(hp_rec)
            if int(hp.get("y1") or 0) > int(hp.get("y0") or 0) or int(hp.get("y0") or 0) < 0:
                hp_draw_list.append({**hp, "id": wid})
        if hp_draw_list:
            hairpins_by_uk[j.unit_key] = hp_draw_list

        # Build octave_candidates & Emerald O#:8va / O#:8vb overlay list from raw_octs
        oct_cands_meta: list[dict[str, Any]] = []
        oct_draw_list: list[dict[str, Any]] = []
        if raw_octs:
            # Check which measures already carry an octave_shift in saved windows so we never duplicate
            existing_oct_m: set[tuple[int, str]] = set()
            for gm_o in gms_u:
                mc_o = saved_by_uk_m.get((j.unit_key, gm_o))
                if not mc_o:
                    continue
                for dk_o in ("header_directions", "directions"):
                    for dr_o in (mc_o.get(dk_o) or []):
                        if isinstance(dr_o, dict) and str(dr_o.get("type") or "").lower() in ("octave_shift", "octave-shift"):
                            st_tp = str(dr_o.get("shift_type") or "").strip().lower()
                            if st_tp in ("down", "up"):
                                existing_oct_m.add((gm_o, st_tp))
                for v_o in (mc_o.get("voices") or []):
                    if not isinstance(v_o, dict):
                        continue
                    for ev_o in (v_o.get("events") or []):
                        if not isinstance(ev_o, dict):
                            continue
                        for dk_o in ("directions_before", "directions_after"):
                            for dr_o in (ev_o.get(dk_o) or []):
                                if isinstance(dr_o, dict) and str(dr_o.get("type") or "").lower() in ("octave_shift", "octave-shift"):
                                    st_tp = str(dr_o.get("shift_type") or "").strip().lower()
                                    if st_tp in ("down", "up"):
                                        existing_oct_m.add((gm_o, st_tp))
            for idx_o, oc in enumerate(raw_octs, start=1):
                oid = f"O{idx_o}"
                _oc_side = str(oc.get("side") or "above").strip().lower()
                _oc_cy = 0.0 if _oc_side == "above" else 9999.0
                sm_o, sv_o, si_o, st_o = _map_x_clean_to_saved_note(j, float(oc["x0"]), u4a, saved_by_uk_m, cy_clean=_oc_cy)
                em_o, ev_o, ei_o, _ = _map_x_clean_to_saved_note(j, float(oc["x1"]), u4a, saved_by_uk_m, cy_clean=_oc_cy)
                if sm_o == em_o and ei_o < si_o:
                    si_o, ei_o = ei_o, si_o
                _sh_type = str(oc.get("shift_type") or ("down" if _oc_side == "above" else "up"))
                _oc_staff = 1 if _oc_side == "above" else (int(len(j.staves)) if len(j.staves) >= 2 else st_o)
                oct_rec = {
                    "id": oid,
                    "unit_key": j.unit_key,
                    "label": str(oc.get("label") or ("8va" if _sh_type == "down" else "8vb")),
                    "shift_type": _sh_type,
                    "size": int(oc.get("size") or 8),
                    "start_m": sm_o,
                    "start_voice": sv_o,
                    "start_idx": si_o,
                    "stop_m": em_o,
                    "stop_voice": ev_o,
                    "stop_idx": ei_o,
                    "staff": _oc_staff,
                    "side": _oc_side,
                    "already_written": (sm_o, _sh_type) in existing_oct_m,
                }
                oct_cands_meta.append(oct_rec)
                oct_draw_list.append({**oc, "id": oid})
            if oct_draw_list:
                octaves_by_uk[j.unit_key] = oct_draw_list

        # Collect un-written Copista dynamic candidates (conf >= 0.22) for Amber D#:pp corridor badges & dynamics_checklist
        # Applies Step 3 R2 rules: instrumental below-staff prior (reject upper-neighbor bleed) + no double dynamic on same beat!
        dyn_cands_meta: list[dict[str, Any]] = []
        dyn_draw_list: list[dict[str, Any]] = []
        d_seq = 0
        _inst_probe_d = f"{j.canonical_instrument or ''} {j.label_zh or ''}".lower()
        _is_vocal_d = any(k in _inst_probe_d for k in ("soprano", "alto", "tenor", "baritone", "bass voice", "choir", "chorus", "voice", "vocal", "声", "合唱", "唱"))
        for gm_d in gms_u:
            mc_d = saved_by_uk_m.get((j.unit_key, gm_d))
            existing_dyns_m: set[str] = set()
            existing_dyn_onsets: set[tuple[int, int]] = set()  # (voice, note_idx) already carrying a dynamic
            if mc_d:
                for dk in ("header_directions", "directions"):
                    for dr in (mc_d.get(dk) or []):
                        if isinstance(dr, dict) and str(dr.get("type") or "").lower() == "dynamics":
                            existing_dyns_m.add(str(dr.get("value") or "").strip().lower())
                            existing_dyn_onsets.add((1, 0))
                for v_d in (mc_d.get("voices") or []):
                    if not isinstance(v_d, dict):
                        continue
                    vid_d = int(v_d.get("voice") or 1)
                    n_i_d = 0
                    for ev_d in (v_d.get("events") or []):
                        if not isinstance(ev_d, dict):
                            continue
                        is_head_n = str(ev_d.get("kind") or "note").lower() == "note" and not ev_d.get("chord")
                        for dk in ("directions_before", "directions_after", "directions"):
                            for dr in (ev_d.get(dk) or []):
                                if isinstance(dr, dict) and str(dr.get("type") or "").lower() == "dynamics":
                                    existing_dyns_m.add(str(dr.get("value") or "").strip().lower())
                                    existing_dyn_onsets.add((vid_d, n_i_d))
                        if is_head_n:
                            n_i_d += 1
            for dd in ((den_by_m.get(gm_d) or {}).get("det_dynamics") or []):
                if not isinstance(dd, dict):
                    continue
                d_val = str(dd.get("value") or "").strip().lower()
                d_conf = float(dd.get("conf") or 0.0)
                if not d_val or d_conf < 0.22 or d_val in existing_dyns_m:
                    continue
                # Instrumental single-staff below-staff prior: reject upper-neighbor dynamic bleeding from above
                if int(j.n_staves or 1) == 1 and not _is_vocal_d and dd.get("cy_clean") is not None:
                    if float(dd["cy_clean"]) < st_y0_c - 1.5 * avg_sp_j:
                        continue
                dm_h, dv_h, di_h, dst_h = _map_x_clean_to_saved_note(
                    j, float(dd.get("cx_clean") or 0.0), u4a, saved_by_uk_m,
                    cy_clean=(float(dd["cy_clean"]) if dd.get("cy_clean") is not None else None),
                )
                # Step 3 R2 same-beat exclusion: skip if this exact onset already carries a dynamic
                if (dv_h, di_h) in existing_dyn_onsets:
                    continue
                d_seq += 1
                did = f"D{d_seq}"
                dyn_cands_meta.append({
                    "id": did,
                    "unit_key": j.unit_key,
                    "m": dm_h,
                    "voice": dv_h,
                    "idx": di_h,
                    "value": d_val,
                    "staff": dst_h,
                    "conf": round(d_conf, 2),
                })
                dyn_draw_list.append({
                    "id": did,
                    "value": d_val,
                    "cx_clean": float(dd.get("cx_clean") or 0.0),
                    "conf": d_conf,
                })
                existing_dyn_onsets.add((dv_h, di_h))
        if dyn_draw_list:
            dynamics_by_uk[j.unit_key] = dyn_draw_list

        # Build un-written slur/tie curve candidates from Copista det_curve_boxes for Blue S#:slur / Indigo T#:tie badges & curve_checklist
        curve_cands_meta: list[dict[str, Any]] = []
        curve_draw_list: list[dict[str, Any]] = []
        if raw_curve_boxes:
            onset_groups_by_v = _get_voice_onset_groups(j, gms_u, saved_by_uk_m)
            # Lookup map (voice, gm, idx) -> position in onset_groups_by_v[voice]
            onset_pos_map: dict[tuple[int, int, int], int] = {}
            for vid_o, seq_o in onset_groups_by_v.items():
                for pos_i, og in enumerate(seq_o):
                    onset_pos_map[(vid_o, int(og["gm"]), int(og["idx"]))] = pos_i
            seen_span_best: dict[tuple[int, int, int, int, int, int], dict[str, Any]] = {}
            for rcb in raw_curve_boxes:
                _conc_c = str(rcb.get("concavity") or "")
                _cy_c = 0.5 * (float(rcb.get("y0_clean") or 0.0) + float(rcb.get("y1_clean") or 0.0))
                sm_c, sv_c, si_c, st_c = _map_x_clean_to_saved_note(
                    j, float(rcb["x0_clean"]), u4a, saved_by_uk_m, concavity=_conc_c, cy_clean=_cy_c
                )
                em_c, ev_c, ei_c, _ = _map_x_clean_to_saved_note(
                    j, float(rcb["x1_clean"]), u4a, saved_by_uk_m, concavity=_conc_c, cy_clean=_cy_c
                )
                # Multi-voice collapse fallback: if concavity-picked voice (e.g. sparse bass half-note v6)
                # collapses both curve endpoints onto the same single note, retry excluding that voice
                # so bottom slurs under upper chord voices (e.g. M1/M3 LH v5) map cleanly instead of dropping!
                if sm_c == em_c and sv_c == ev_c and si_c == ei_c:
                    _ex_v = {sv_c}
                    sm2, sv2, si2, st2 = _map_x_clean_to_saved_note(
                        j, float(rcb["x0_clean"]), u4a, saved_by_uk_m, concavity="", cy_clean=_cy_c, exclude_voices=_ex_v
                    )
                    em2, ev2, ei2, _ = _map_x_clean_to_saved_note(
                        j, float(rcb["x1_clean"]), u4a, saved_by_uk_m, concavity="", cy_clean=_cy_c, exclude_voices=_ex_v
                    )
                    if not (sm2 == em2 and sv2 == ev2 and si2 == ei2):
                        sm_c, sv_c, si_c, st_c = sm2, sv2, si2, st2
                        em_c, ev_c, ei_c = em2, ev2, ei2
                # Keep same voice when start and stop sit in one voice sequence
                if ev_c != sv_c and (sv_c, em_c, ei_c) in onset_pos_map:
                    ev_c = sv_c
                if (em_c, ei_c) < (sm_c, si_c):
                    sm_c, sv_c, si_c, em_c, ev_c, ei_c = em_c, ev_c, ei_c, sm_c, sv_c, si_c
                if sm_c == em_c and sv_c == ev_c and si_c == ei_c:
                    continue
                span_k = (sm_c, sv_c, si_c, em_c, ev_c, ei_c)
                prev_b = seen_span_best.get(span_k)
                if prev_b is None or float(rcb.get("conf") or 0.0) > float(prev_b.get("conf") or 0.0):
                    seen_span_best[span_k] = {**rcb, "staff": st_c}

            s_seq, t_seq = 0, 0
            for span_k in sorted(seen_span_best.keys()):
                sm_c, sv_c, si_c, em_c, ev_c, ei_c = span_k
                rcb = seen_span_best[span_k]
                st_c = int(rcb.get("staff") or 1)
                seq_v = onset_groups_by_v.get(sv_c) or []
                pos_s = onset_pos_map.get((sv_c, sm_c, si_c))
                pos_e = onset_pos_map.get((ev_c, em_c, ei_c))
                og_s = seq_v[pos_s] if (pos_s is not None and pos_s < len(seq_v)) else None
                og_e = seq_v[pos_e] if (pos_e is not None and pos_e < len(seq_v)) else None

                # Classify tie vs slur: immediately adjacent non-grace onsets sharing >=1 exact pitch => tie
                is_tie_cand = False
                if og_s and og_e and sv_c == ev_c and pos_s is not None and pos_e is not None:
                    # Check adjacency ignoring grace notes
                    between_non_grace = [
                        g for g in seq_v[pos_s + 1 : pos_e] if not g.get("grace")
                    ]
                    if pos_e > pos_s and not between_non_grace and not og_s.get("grace") and not og_e.get("grace"):
                        ps_s = {str(e.get("pitch") or "").strip().upper() for e in og_s["events"] if e.get("pitch")}
                        ps_e = {str(e.get("pitch") or "").strip().upper() for e in og_e["events"] if e.get("pitch")}
                        if ps_s & ps_e:
                            is_tie_cand = True

                # Skip if already written in Phase 1 saved window!
                already_done = False
                if og_s and og_e:
                    if is_tie_cand:
                        has_s_t = any("start" in [str(t).lower() for t in (e.get("ties") or [])] for e in og_s["events"])
                        has_e_t = any("stop" in [str(t).lower() for t in (e.get("ties") or [])] for e in og_e["events"])
                        if has_s_t and has_e_t:
                            already_done = True
                    else:
                        has_s_sl = any(
                            ((isinstance(sl, dict) and sl.get("type") == "start") or (isinstance(sl, str) and sl.strip().lower() == "start"))
                            for e in og_s["events"]
                            for sl in (e.get("slurs") or [])
                        )
                        has_e_sl = any(
                            ((isinstance(sl, dict) and sl.get("type") == "stop") or (isinstance(sl, str) and sl.strip().lower() == "stop"))
                            for e in og_e["events"]
                            for sl in (e.get("slurs") or [])
                        )
                        if has_s_sl and has_e_sl:
                            already_done = True
                if already_done:
                    continue

                if is_tie_cand:
                    t_seq += 1
                    cid = f"T{t_seq}"
                    ckind = "tie"
                else:
                    s_seq += 1
                    cid = f"S{s_seq}"
                    ckind = "slur"
                c_rec = {
                    "id": cid,
                    "kind": ckind,
                    "unit_key": j.unit_key,
                    "start_m": sm_c,
                    "start_voice": sv_c,
                    "start_idx": si_c,
                    "stop_m": em_c,
                    "stop_voice": ev_c,
                    "stop_idx": ei_c,
                    "staff": st_c,
                    "conf": round(float(rcb.get("conf") or 0.0), 2),
                }
                curve_cands_meta.append(c_rec)
                curve_draw_list.append({
                    **rcb,
                    "id": cid,
                    "kind": ckind,
                })
        if curve_draw_list:
            curves_by_uk[j.unit_key] = curve_draw_list

        # Zero-cost local RapidOCR corridor text radar (playing techniques, tempos, mutes, bowing, trills)
        from app.step4_omr.copista_draft import detect_corridor_text_for_job
        words_cands_meta: list[dict[str, Any]] = []
        words_draw_list: list[dict[str, Any]] = []
        raw_text_hits = detect_corridor_text_for_job(j)
        if raw_text_hits:
            # Collect already-written words/trills per measure on this unit so we only list un-written candidates
            existing_words_by_m: dict[int, list[str]] = {}
            existing_trill_ms: set[int] = set()
            for gm_w in gms_u:
                mc_w = saved_by_uk_m.get((j.unit_key, gm_w))
                if not mc_w:
                    continue
                wlist_m: list[str] = []
                for dk in ("header_directions", "directions"):
                    for dr in (mc_w.get(dk) or []):
                        if isinstance(dr, dict) and str(dr.get("type") or "").lower() == "words":
                            wt = str(dr.get("text") or dr.get("value") or "").strip().lower()
                            if wt:
                                wlist_m.append(wt)
                for v_w in (mc_w.get("voices") or []):
                    if not isinstance(v_w, dict):
                        continue
                    for ev_w in (v_w.get("events") or []):
                        if not isinstance(ev_w, dict):
                            continue
                        if ev_w.get("trill") or any("trill" in str(x).lower() for x in (ev_w.get("ornaments") or [])):
                            existing_trill_ms.add(gm_w)
                        for dk in ("directions_before", "directions_after", "directions"):
                            for dr in (ev_w.get(dk) or []):
                                if isinstance(dr, dict) and str(dr.get("type") or "").lower() == "words":
                                    wt = str(dr.get("text") or dr.get("value") or "").strip().lower()
                                    if wt:
                                        wlist_m.append(wt)
                if wlist_m:
                    existing_words_by_m[gm_w] = wlist_m
            x_seq = 0
            for th in raw_text_hits:
                wm_h, wv_h, wi_h, wst_h = _map_x_clean_to_saved_note(
                    j, float(th["cx_clean"]), u4a, saved_by_uk_m, cy_clean=float(th.get("cy_clean") or 0.0)
                )
                txt_h = str(th["text"])
                low_h = re.sub(r"[^a-zA-ZÀ-ÿ]+", "", txt_h).lower()
                is_tr_h = bool(th.get("is_trill"))
                if is_tr_h and wm_h in existing_trill_ms:
                    continue
                if not is_tr_h and any(low_h and (low_h in re.sub(r"[^a-zA-ZÀ-ÿ]+", "", ew).lower() or re.sub(r"[^a-zA-ZÀ-ÿ]+", "", ew).lower() in low_h) for ew in (existing_words_by_m.get(wm_h) or [])):
                    continue
                x_seq += 1
                xid = f"X{x_seq}"
                words_cands_meta.append({
                    "id": xid,
                    "unit_key": j.unit_key,
                    "m": wm_h,
                    "voice": wv_h,
                    "idx": wi_h,
                    "text": txt_h,
                    "is_trill": is_tr_h,
                    "side": str(th.get("side") or "above"),
                    "staff": wst_h,
                    "conf": float(th.get("conf") or 0.0),
                })
                words_draw_list.append({**th, "id": xid})
        if words_draw_list:
            words_by_uk[j.unit_key] = words_draw_list

        # Collect per-staff 0-based onset ticks for R2 non-occluding outer-margin RH#/LH# rulers
        # (proven to eliminate counting collapse on dense 10-28 note bars without touching engraved ink).
        u_ticks: list[tuple[float, int]] = []
        u_rh_ticks: list[tuple[float, int]] = []
        u_lh_ticks: list[tuple[float, int]] = []
        for m_4a in (u4a.get("measures") or []):
            anc_cxs: list[float] = []
            rh_cxs: list[float] = []
            lh_cxs: list[float] = []
            for a in (m_4a.get("anchors") or []):
                if a.get("kind") == "note" and not a.get("chord") and not a.get("grace") and isinstance(a.get("cx_clean"), (int, float)):
                    cx_v = float(a["cx_clean"])
                    if not anc_cxs or abs(cx_v - anc_cxs[-1]) > 5.0:
                        anc_cxs.append(cx_v)
                    st_a = int(a.get("staff") or 1)
                    if st_a == 1:
                        if not rh_cxs or abs(cx_v - rh_cxs[-1]) > 4.0:
                            rh_cxs.append(cx_v)
                    elif st_a == 2:
                        if not lh_cxs or abs(cx_v - lh_cxs[-1]) > 4.0:
                            lh_cxs.append(cx_v)
            for ti, cx_v in enumerate(rh_cxs):
                u_rh_ticks.append((cx_v, ti))
            for ti, cx_v in enumerate(lh_cxs):
                u_lh_ticks.append((cx_v, ti))
            if not anc_cxs:
                continue
            step_t = 6 if len(anc_cxs) >= 16 else (4 if len(anc_cxs) >= 8 else 2)
            for ti in range(0, len(anc_cxs), step_t):
                u_ticks.append((anc_cxs[ti], ti))
            if (len(anc_cxs) - 1) % step_t >= 2:
                u_ticks.append((anc_cxs[-1], len(anc_cxs) - 1))
        if u_ticks:
            note_ticks_by_uk[j.unit_key] = u_ticks
        if u_rh_ticks:
            rh_ticks_by_uk[j.unit_key] = u_rh_ticks
        if u_lh_ticks:
            lh_ticks_by_uk[j.unit_key] = u_lh_ticks

        active_jobs.append(j)
        unit_meta_by_uk[j.unit_key] = {
            "unit_key": j.unit_key,
            "instrument": j.label_zh or j.canonical_instrument or j.unit_key,
            "measures": gms_u,
            "note_index_lines": bar_index_lines,
            "missing_hints": gap_notes,
            "hairpin_candidates": hp_cands_meta,
            "octave_candidates": oct_cands_meta,
            "dynamics_candidates": dyn_cands_meta,
            "curve_candidates": curve_cands_meta,
            "words_candidates": words_cands_meta,
        }

    # Remove stale spanner JPGs from previous runs before rendering fresh packed sheets
    if span_dir.is_dir():
        for old_jpg in span_dir.glob("*.jpg"):
            try:
                old_jpg.unlink()
            except Exception:
                pass

    raw_plates = render_workbuddy_spanner_plates_packed(
        active_jobs,
        span_dir,
        mode=mode,
        hairpins_by_uk=hairpins_by_uk,
        dynamics_by_uk=dynamics_by_uk,
        curves_by_uk=curves_by_uk,
        words_by_uk=words_by_uk,
        octaves_by_uk=octaves_by_uk,
        note_ticks_by_uk=note_ticks_by_uk,
        rh_ticks_by_uk=rh_ticks_by_uk,
        lh_ticks_by_uk=lh_ticks_by_uk,
    )

    # Build Step-4 high-res micro-zoom contact sheets (<=960x960, 6 tiles/sheet) for tiny suspicious marks:
    # 1) duplicate-pitch chords (check ♮/#), 2) detected dynamics (verify mp vs mf vs p/f),
    # 3) detected articulations (check staccato . / accent > / tenuto -), 4) multi-note pixel_2d hairpins (< vs >).
    from app.step4_omr.copista_draft import render_workbuddy_micro_zoom_sheets

    mz_targets: list[dict[str, Any]] = []
    mz_checklist: list[str] = []
    z_seq = 0
    for j in active_jobs:
        u4a_z = u4a_by_uk.get(j.unit_key) or {}
        staves_z = u4a_z.get("staves_matched") or []
        sp_z = max(6.0, float(getattr(j, "sp", 10.0) or 10.0))
        gms_z = sorted({int(m.get("global_m") or 0) for m in (u4a_z.get("measures") or []) if m.get("global_m")})
        m4a_by_gm = {int(m.get("global_m") or 0): m for m in (u4a_z.get("measures") or []) if m.get("global_m")}

        def _staff_y_band(st_num: int) -> tuple[float, float]:
            for _sm in staves_z:
                if int(_sm.get("staff_local_idx") or 1) == st_num:
                    return float(_sm.get("y0_clean") or 0.0), float(_sm.get("y1_clean") or (4.0 * sp_z))
            return 0.0, 4.0 * sp_z

        for gm_z in gms_z:
            m4a_z = m4a_by_gm.get(gm_z) or {}
            den_z = m4a_z.get("density") or {}
            mc_z = saved_by_uk_m.get((j.unit_key, gm_z))
            ancs_z = m4a_z.get("anchors") or []

            # 1) Duplicate-pitch chords in saved window (e.g. E#4 + E#4 -> check ♮/#)
            if mc_z:
                for _vz in (mc_z.get("voices") or []):
                    if not isinstance(_vz, dict):
                        continue
                    _vid_z = int(_vz.get("voice") or 1)
                    _def_st_z = int(_vz.get("default_staff") or (2 if _vid_z >= 5 else 1))
                    _cur_grp: list[dict[str, Any]] = []
                    _on_i = -1
                    _dup_hits: list[tuple[int, int, str]] = []
                    for _evz in (_vz.get("events") or []):
                        if not isinstance(_evz, dict) or _evz.get("kind") != "note" or _evz.get("grace"):
                            continue
                        if not _evz.get("chord"):
                            if len(_cur_grp) >= 2:
                                _ps_seen: set[str] = set()
                                for _ce_g in _cur_grp:
                                    _p_u = str(_ce_g.get("pitch") or "").strip().upper()
                                    if _p_u and _p_u in _ps_seen:
                                        _dup_hits.append((_on_i, int(_cur_grp[0].get("staff") or _def_st_z), _p_u))
                                        break
                                    if _p_u:
                                        _ps_seen.add(_p_u)
                            _on_i += 1
                            _cur_grp = [_evz]
                        else:
                            _cur_grp.append(_evz)
                    if len(_cur_grp) >= 2:
                        _ps_seen = set()
                        for _ce_g in _cur_grp:
                            _p_u = str(_ce_g.get("pitch") or "").strip().upper()
                            if _p_u and _p_u in _ps_seen:
                                _dup_hits.append((_on_i, int(_cur_grp[0].get("staff") or _def_st_z), _p_u))
                                break
                            if _p_u:
                                _ps_seen.add(_p_u)
                    if _dup_hits:
                        _ts_z = str(mc_z.get("time_sig") or "").strip()
                        _pt_z = _parse_meter_fraction(_ts_z) if _ts_z else None
                        _bq_z = float(_pt_z[2]) if _pt_z else None
                        _norm_ancs_z = _normalize_polyphonic_bar_anchors(
                            gm_z, list(ancs_z), bar_q=_bq_z, is_unmeasured=bool(mc_z.get("unmeasured")), staves_matched=staves_z
                        )
                    else:
                        _norm_ancs_z = []
                    for _hit_idx, _hit_st, _hit_p in _dup_hits:
                        _v_ancs = sorted(
                            [
                                a for a in _norm_ancs_z
                                if a.get("kind") == "note" and not a.get("chord") and not a.get("grace")
                                and int(a.get("voice") or 1) == _vid_z
                            ],
                            key=lambda a: float(a.get("cx_clean") or 0.0),
                        )
                        if not _v_ancs:
                            _v_ancs = sorted(
                                [
                                    a for a in _norm_ancs_z
                                    if a.get("kind") == "note" and not a.get("chord") and not a.get("grace")
                                    and int(a.get("staff") or 1) == _hit_st
                                ],
                                key=lambda a: float(a.get("cx_clean") or 0.0),
                            )
                        if not _v_ancs:
                            continue
                        _a_ref = _v_ancs[min(_hit_idx, len(_v_ancs) - 1)]
                        _cx_r = float(_a_ref.get("cx_clean") or 0.0)
                        _sy0, _sy1 = _staff_y_band(_hit_st)
                        z_seq += 1
                        zid = f"Z{z_seq}"
                        mz_targets.append({
                            "id": zid,
                            "kind": "dup_chord",
                            "image_path": str(j.clean_path),
                            "crop_box": (_cx_r - 4.8 * sp_z, _sy0 - 2.6 * sp_z, _cx_r + 4.4 * sp_z, _sy1 + 2.6 * sp_z),
                            "focus_x": _cx_r,
                            "label": f"[{zid}] M{gm_z}:v{_vid_z}#{_hit_idx} {_hit_p}+{_hit_p} 查还原/升号",
                        })
                        mz_checklist.append(f"{zid}: M{gm_z} {j.unit_key} v{_vid_z}#{_hit_idx} 同音和弦({_hit_p}+{_hit_p}) 核对左侧 ♮/# -> accidental_fixes")

                    # 1b) Chromatic repeated-pitch pairs in dense fast runs (e.g. D#6->D#6, A#5->A#5, E#6->E#6):
                    # In dense 16th/32nd/64th passages, two adjacent identical altered pitches often hide a squeezed ♮!
                    _v_heads_z = [
                        (hi_c, ev_c)
                        for hi_c, ev_c in enumerate(
                            e for e in (_vz.get("events") or [])
                            if isinstance(e, dict) and e.get("kind") == "note" and not e.get("chord") and not e.get("grace")
                        )
                    ]
                    if len(_v_heads_z) >= 12:
                        _chrom_hits: list[tuple[int, int, str]] = []
                        for _ci_h in range(len(_v_heads_z) - 1):
                            _i1, _e1 = _v_heads_z[_ci_h]
                            _i2, _e2 = _v_heads_z[_ci_h + 1]
                            if str(_e1.get("type") or "").lower() not in ("16th", "32nd", "64th"):
                                continue
                            if str(_e2.get("type") or "").lower() not in ("16th", "32nd", "64th"):
                                continue
                            _p1 = str(_e1.get("pitch") or "").strip().upper()
                            _p2 = str(_e2.get("pitch") or "").strip().upper()
                            if _p1 and _p1 == _p2 and ("#" in _p1 or "B" in _p1[1:]) and not _e1.get("ties"):
                                # Skip true repeated-note ostinato (3+ consecutive identical pitches)
                                # AND symmetric palindromic broken-chord patterns A-B-B-A (e.g. C#5-E#5-E#5-C#5)
                                # unless Step 4a actually detected a printed natural sign in this bar!
                                _p0 = str(_v_heads_z[_ci_h - 1][1].get("pitch") or "").strip().upper() if _ci_h > 0 else ""
                                _p3 = str(_v_heads_z[_ci_h + 2][1].get("pitch") or "").strip().upper() if _ci_h + 2 < len(_v_heads_z) else ""
                                if _p0 == _p1 or _p3 == _p1:
                                    continue
                                if _p0 and _p0 == _p3:
                                    _e1_st = int(_e1.get("staff") or _def_st_z)
                                    _bar_has_nat_z = any(
                                        int(a.get("staff") or 1) == _e1_st
                                        and (
                                            bool(a.get("bar_has_natural"))
                                            or str(a.get("printed_accid_bound") or "") == "accid_natural"
                                        )
                                        for a in (ancs_z or [])
                                    )
                                    if not _bar_has_nat_z:
                                        continue
                                _chrom_hits.append((_i1, int(_e1.get("staff") or _def_st_z), _p1))
                        if _chrom_hits:
                            if not _norm_ancs_z:
                                _ts_z = str(mc_z.get("time_sig") or "").strip()
                                _pt_z = _parse_meter_fraction(_ts_z) if _ts_z else None
                                _bq_z = float(_pt_z[2]) if _pt_z else None
                                _norm_ancs_z = _normalize_polyphonic_bar_anchors(
                                    gm_z, list(ancs_z), bar_q=_bq_z, is_unmeasured=bool(mc_z.get("unmeasured")), staves_matched=staves_z
                                )
                            _v_ancs_ch = sorted(
                                [
                                    a for a in _norm_ancs_z
                                    if a.get("kind") == "note" and not a.get("chord") and not a.get("grace")
                                    and int(a.get("voice") or 1) == _vid_z
                                ],
                                key=lambda a: float(a.get("cx_clean") or 0.0),
                            )
                            for _ci_idx, _ci_st, _ci_p in _chrom_hits[:4]:
                                if not _v_ancs_ch:
                                    break
                                _a_ch1 = _v_ancs_ch[min(_ci_idx, len(_v_ancs_ch) - 1)]
                                _a_ch2 = _v_ancs_ch[min(_ci_idx + 1, len(_v_ancs_ch) - 1)]
                                _cx_mid = 0.5 * (float(_a_ch1.get("cx_clean") or 0.0) + float(_a_ch2.get("cx_clean") or 0.0))
                                _sy0, _sy1 = _staff_y_band(_ci_st)
                                z_seq += 1
                                zid = f"Z{z_seq}"
                                mz_targets.append({
                                    "id": zid,
                                    "kind": "dup_chord",
                                    "image_path": str(j.clean_path),
                                    "crop_box": (_cx_mid - 4.8 * sp_z, _sy0 - 3.0 * sp_z, _cx_mid + 4.8 * sp_z, _sy1 + 2.4 * sp_z),
                                    "focus_x": float(_a_ch1.get("cx_clean") or _cx_mid),
                                    "label": f"[{zid}] M{gm_z}:v{_vid_z}#{_ci_idx} {_ci_p}x2 查半音还原",
                                })
                                mz_checklist.append(f"{zid}: M{gm_z} {j.unit_key} v{_vid_z}#{_ci_idx} 相邻同音({_ci_p}->{_ci_p}) 核对前音是否带 ♮ -> accidental_fixes")

            # 1c) Local accidental conflicts flagged by _decode_alters or half-bar rescan
            # (dense-chord ambiguous binding, neural vs glyph conflict, or full-bar vs half-bar disagreement)
            _conf_ancs_z = [
                a for a in (ancs_z or [])
                if isinstance(a, dict) and a.get("kind") == "note" and str(a.get("accid_conflict") or "").strip()
            ]
            if _conf_ancs_z:
                _seen_conf_xy: list[tuple[float, float]] = []
                _conf_added = 0
                for _ca in _conf_ancs_z:
                    if _conf_added >= 4:
                        break
                    _cax = float(_ca.get("cx_clean") or 0.0)
                    _cay = float(_ca.get("cy_clean") or 0.0)
                    # Deduplicate same chord cluster / nearby conflict tiles
                    if any(abs(_cax - ox) <= 2.2 * sp_z and abs(_cay - oy) <= 2.5 * sp_z for ox, oy in _seen_conf_xy):
                        continue
                    _seen_conf_xy.append((_cax, _cay))
                    _cm_z, _cv_z, _ci_z, _cst_z = _map_x_clean_to_saved_note(j, _cax, u4a_z, saved_by_uk_m, cy_clean=_cay)
                    _creason = str(_ca.get("accid_conflict") or "conflict").strip()
                    _cpitch = str(_ca.get("pitch_draft") or "")
                    _sy0, _sy1 = _staff_y_band(_cst_z)
                    _cy_lo = min(_sy0 - 2.4 * sp_z, _cay - 2.6 * sp_z)
                    _cy_hi = max(_sy1 + 2.4 * sp_z, _cay + 2.6 * sp_z)
                    z_seq += 1
                    zid = f"Z{z_seq}"
                    mz_targets.append({
                        "id": zid,
                        "kind": "dup_chord",
                        "image_path": str(j.clean_path),
                        "crop_box": (_cax - 4.8 * sp_z, _cy_lo, _cax + 4.0 * sp_z, _cy_hi),
                        "focus_x": _cax,
                        "label": f"[{zid}] M{_cm_z}:v{_cv_z}#{_ci_z} 密集变音冲突({_cpitch})",
                    })
                    mz_checklist.append(
                        f"{zid}: M{_cm_z} {j.unit_key} v{_cv_z}#{_ci_z} staff={_cst_z} 密集变音冲突({_creason}, 当前{_cpitch}) 核对左侧 ♮/#/× -> accidental_fixes"
                    )
                    _conf_added += 1

            # 2) Detected dynamics (dedup overlapping mp/p so composite mp wins; zoom to verify mp vs mf vs p/f)
            _raw_dyns_z = [dict(dd) for dd in (den_z.get("det_dynamics") or []) if isinstance(dd, dict) and str(dd.get("value") or "").strip()]
            _sup_dz: set[int] = set()
            for _id_c, _dc in enumerate(_raw_dyns_z):
                _vc_s = str(_dc.get("value") or "").strip().lower()
                if len(_vc_s) < 2 or float(_dc.get("conf") or 0.0) < 0.35:
                    continue
                for _id_s, _ds in enumerate(_raw_dyns_z):
                    if _id_s == _id_c:
                        continue
                    _vs_s = str(_ds.get("value") or "").strip().lower()
                    if len(_vs_s) == 1 and _vs_s in _vc_s:
                        if abs(float(_ds.get("cx_clean") or 0.0) - float(_dc.get("cx_clean") or 0.0)) <= 2.6 * sp_z:
                            _sup_dz.add(_id_s)
            for _id_k, _dd_z in enumerate(_raw_dyns_z):
                if _id_k in _sup_dz or float(_dd_z.get("conf") or 0.0) < 0.35:
                    continue
                _dx_z = float(_dd_z.get("cx_clean") or 0.0)
                _dy_z = float(_dd_z.get("cy_clean") or 0.0)
                _dm_z, _dv_z, _di_z, _dst_z = _map_x_clean_to_saved_note(j, _dx_z, u4a_z, saved_by_uk_m, cy_clean=_dy_z)
                z_seq += 1
                zid = f"Z{z_seq}"
                _dval_z = str(_dd_z["value"]).strip().lower()
                mz_targets.append({
                    "id": zid,
                    "kind": "dynamic",
                    "image_path": str(j.clean_path),
                    "crop_box": (_dx_z - 3.8 * sp_z, _dy_z - 3.0 * sp_z, _dx_z + 4.2 * sp_z, _dy_z + 3.0 * sp_z),
                    "focus_x": _dx_z,
                    "label": f"[{zid}] M{_dm_z}:v{_dv_z}#{_di_z} 查强弱(候:{_dval_z})",
                })
                mz_checklist.append(f"{zid}: M{_dm_z} {j.unit_key} v{_dv_z}#{_di_z} staff={_dst_z} 核对强弱字形(候选 {_dval_z}) -> dynamics")

            # 3) Detected articulations (staccato . / staccatissimo ▼ / accent > / tenuto -)
            _art_lbl_map = {
                "artic_stacc": "staccato",
                "artic_acc": "accent",
                "artic_ten": "tenuto",
                "artic_marc": "strong-accent",
                "artic_stacciss": "staccatissimo",
                "artic_acc-soft": "soft-accent",
            }
            for _ab in (den_z.get("det_artic_boxes") or []):
                if not isinstance(_ab, dict) or float(_ab.get("conf") or 0.0) < 0.22:
                    continue
                _ax_z = float(_ab.get("cx_clean") or 0.0)
                _ay_z = float(_ab.get("cy_clean") or 0.0)
                _am_z, _av_z, _ai_z, _ast_z = _map_x_clean_to_saved_note(j, _ax_z, u4a_z, saved_by_uk_m, cy_clean=_ay_z)
                _cand_art = _art_lbl_map.get(str(_ab.get("label") or "").strip().lower(), "artic")
                # Skip tile if high-conf articulation was ALREADY pre-populated & kept on that exact note
                _already_has_art = False
                if mc_z and float(_ab.get("conf") or 0.0) >= 0.65:
                    for _va_chk in (mc_z.get("voices") or []):
                        if int(_va_chk.get("voice") or 1) == _av_z:
                            _vh_chk = [e for e in (_va_chk.get("events") or []) if isinstance(e, dict) and e.get("kind") == "note" and not e.get("chord")]
                            if 0 <= _ai_z < len(_vh_chk) and _cand_art in [str(x).lower() for x in (_vh_chk[_ai_z].get("articulations") or [])]:
                                _already_has_art = True
                            break
                if _already_has_art:
                    continue
                _sy0, _sy1 = _staff_y_band(_ast_z)
                _cy_lo = min(_sy0 - 2.0 * sp_z, _ay_z - 2.4 * sp_z)
                _cy_hi = max(_sy1 + 2.0 * sp_z, _ay_z + 2.4 * sp_z)
                z_seq += 1
                zid = f"Z{z_seq}"
                mz_targets.append({
                    "id": zid,
                    "kind": "articulation",
                    "image_path": str(j.clean_path),
                    "crop_box": (_ax_z - 3.6 * sp_z, _cy_lo, _ax_z + 3.6 * sp_z, _cy_hi),
                    "focus_x": _ax_z,
                    "label": f"[{zid}] M{_am_z}:v{_av_z}#{_ai_z} 查演奏法(候:{_cand_art})",
                })
                mz_checklist.append(f"{zid}: M{_am_z} {j.unit_key} v{_av_z}#{_ai_z} staff={_ast_z} 核对演奏法(候选 {_cand_art}) -> articulations")

            # 3b) 2D Articulation Ink Sentinel: catches small staccato dots / staccatissimo wedges
            # invisible at Level A when Copista det_artic_boxes missed a staff (e.g. M11 LH dots).
            _art_staves_covered = {
                int(_map_x_clean_to_saved_note(j, float(_ab.get("cx_clean") or 0.0), u4a_z, saved_by_uk_m, cy_clean=float(_ab.get("cy_clean") or 0.0))[3])
                for _ab in (den_z.get("det_artic_boxes") or [])
                if isinstance(_ab, dict) and float(_ab.get("conf") or 0.0) >= 0.22
            }
            if Path(j.clean_path).is_file():
                try:
                    import numpy as _np_s
                    from PIL import Image as _PIL_Im
                    from app.step4_omr.vision_crops import scan_articulation_ink_sentinel

                    _mi_s = int(gm_z) - int(j.global_m_start)
                    if 0 <= _mi_s < len(j.measure_boxes):
                        _bx0_s = max(0.0, float(j.measure_boxes[_mi_s][0]) - float(j.clean_bbox_px[0]))
                        _bx1_s = float(j.measure_boxes[_mi_s][1]) - float(j.clean_bbox_px[0])
                        _rgb_s = _np_s.asarray(_PIL_Im.open(j.clean_path).convert("RGB"), dtype=_np_s.uint8)
                        for _st_chk in (1, 2) if int(j.n_staves or 1) >= 2 else (1,):
                            if _st_chk in _art_staves_covered:
                                continue
                            _st_nxs = [
                                float(a["cx_clean"])
                                for a in (ancs_z or [])
                                if isinstance(a, dict)
                                and a.get("kind") == "note"
                                and not a.get("chord")
                                and not a.get("grace")
                                and int(a.get("staff") or 1) == _st_chk
                                and isinstance(a.get("cx_clean"), (int, float))
                            ]
                            if len(_st_nxs) < 2:
                                continue
                            _sy0_s, _sy1_s = _staff_y_band(_st_chk)
                            _rep_x = scan_articulation_ink_sentinel(_rgb_s, _sy0_s, _sy1_s, sp_z, _bx0_s, _bx1_s, _st_nxs)
                            if _rep_x is not None:
                                z_seq += 1
                                zid = f"Z{z_seq}"
                                _v_def_s = 5 if _st_chk == 2 else 1
                                mz_targets.append({
                                    "id": zid,
                                    "kind": "articulation",
                                    "image_path": str(j.clean_path),
                                    "crop_box": (_rep_x - 4.8 * sp_z, _sy0_s - 3.6 * sp_z, _rep_x + 4.8 * sp_z, _sy1_s + 3.6 * sp_z),
                                    "focus_x": _rep_x,
                                    "label": f"[{zid}] M{gm_z}:S{_st_chk} 哨兵查跳音点/尖三角",
                                })
                                mz_checklist.append(f"{zid}: M{gm_z} {j.unit_key} v{_v_def_s} staff={_st_chk} 像素哨兵检出疑似跳音/尖三角(核对圆点staccato或尖三角staccatissimo) -> articulations")
                except Exception:
                    pass

        # 4) Hairpins: multi-note -> wide strip (< vs >); 0-length single-note -> articulation tile (accent > vs tenuto -)!
        # Note: hp_draw_list coordinates (x0, y0, x1, y1) live in j.ghost_path space (with corridor intact)!
        _hp_meta_by_id = {str(h.get("id") or ""): h for h in (unit_meta_by_uk.get(j.unit_key, {}).get("hairpin_candidates") or [])}
        _hp_src_path = str(j.ghost_path) if (j.ghost_path and Path(j.ghost_path).is_file()) else str(j.clean_path)
        for _hp_z in (hairpins_by_uk.get(j.unit_key) or []):
            _hp_m = _hp_meta_by_id.get(str(_hp_z.get("id") or "")) or {}
            _is_zero_len_hp = bool(
                _hp_m
                and int(_hp_m.get("start_m") or 0) == int(_hp_m.get("stop_m") or 0)
                and int(_hp_m.get("start_idx") or 0) == int(_hp_m.get("stop_idx") or 0)
            )
            _hx0 = float(_hp_z.get("x0_clean") if _hp_z.get("x0_clean") is not None else (_hp_z.get("x0") or 0.0))
            _hx1 = float(_hp_z.get("x1_clean") if _hp_z.get("x1_clean") is not None else (_hp_z.get("x1") or 0.0))
            _hy0 = float(_hp_z.get("y0_clean") if _hp_z.get("y0_clean") is not None else (_hp_z.get("y0") or 0.0))
            _hy1 = float(_hp_z.get("y1_clean") if _hp_z.get("y1_clean") is not None else (_hp_z.get("y1") or (_hy0 + 2.0 * sp_z)))
            if _is_zero_len_hp:
                # Single-note short mark (typically accent > or tenuto - under a low note) -> zoom as articulation tile!
                _hcx = 0.5 * (_hx0 + _hx1)
                _hcy = 0.5 * (_hy0 + _hy1)
                _zm_0 = int(_hp_m.get("start_m") or j.global_m_start)
                _zv_0 = int(_hp_m.get("start_voice") or 1)
                _zi_0 = int(_hp_m.get("start_idx") or 0)
                _zst_0 = int(_hp_m.get("staff") or (2 if _zv_0 >= 5 else 1))
                z_seq += 1
                zid = f"Z{z_seq}"
                mz_targets.append({
                    "id": zid,
                    "kind": "articulation",
                    "image_path": _hp_src_path,
                    "crop_box": (_hcx - 4.0 * sp_z, _hcy - 4.2 * sp_z, _hcx + 4.0 * sp_z, _hcy + 3.0 * sp_z),
                    "focus_x": _hcx,
                    "label": f"[{zid}] M{_zm_0}:v{_zv_0}#{_zi_0} 查重音/保持音(>/-)",
                })
                mz_checklist.append(f"{zid}: M{_zm_0} {j.unit_key} v{_zv_0}#{_zi_0} staff={_zst_0} 单音短记号核对(accent > 或 tenuto -) -> articulations")
                continue
            if str(_hp_z.get("source") or "pixel_2d") != "pixel_2d":
                continue
            if (_hx1 - _hx0) < 3.5 * sp_z:
                continue
            _ht_sym = "<" if str(_hp_z.get("type") or "") == "crescendo" else ">"
            z_seq += 1
            zid = f"Z{z_seq}"
            mz_targets.append({
                "id": zid,
                "kind": "hairpin",
                "image_path": _hp_src_path,
                "crop_box": (_hx0 - 2.5 * sp_z, _hy0 - 2.2 * sp_z, _hx1 + 2.5 * sp_z, _hy1 + 2.2 * sp_z),
                "label": f"[{zid}] {j.unit_key} {_hp_z.get('id', 'W')} 发夹方向(候:{_ht_sym})",
            })
            mz_checklist.append(f"{zid}: {j.unit_key} {_hp_z.get('id', 'W')} 核对发夹开口方向(候选 {_ht_sym}) -> wedges")

    # Deduplicate identical micro-zoom targets (same kind, source image & target label without [Z#] prefix)
    # so repeated hits on the same note/measure never bloat micro_zoom_sheets with redundant tiles.
    if mz_targets:
        _seen_mz_keys: set[tuple[str, str, str]] = set()
        _dedup_targets: list[dict[str, Any]] = []
        _kept_zids: set[str] = set()
        for _mt in mz_targets:
            _lbl_norm = re.sub(r"^\[Z\d+\]\s*", "", str(_mt.get("label") or "")).strip()
            _dk_mz = (str(_mt.get("kind") or ""), str(_mt.get("image_path") or ""), _lbl_norm)
            if _dk_mz in _seen_mz_keys:
                continue
            _seen_mz_keys.add(_dk_mz)
            _dedup_targets.append(_mt)
            if _mt.get("id"):
                _kept_zids.add(str(_mt["id"]))
        mz_targets = _dedup_targets
        mz_checklist = [
            _cl_item for _cl_item in mz_checklist
            if (str(_cl_item).split(":", 1)[0].strip() in _kept_zids)
        ]

    micro_zoom_sheets = render_workbuddy_micro_zoom_sheets(mz_targets, span_dir)

    # Build calibrated Level D pure-corridor summary sheets for non-note long marks
    # (8va dashed lines & full-width < > hairpins) at full ~1080px sharpness.
    corridor_d_items: list[dict[str, Any]] = []
    for j in active_jobs:
        _sp_d = max(6.0, float(getattr(j, "sp", 10.0) or 10.0))
        _src_d = str(j.ghost_path) if (j.ghost_path and Path(j.ghost_path).is_file()) else str(j.clean_path)
        for _hp_d in (hairpins_by_uk.get(j.unit_key) or []):
            if str(_hp_d.get("source") or "pixel_2d") != "pixel_2d":
                continue
            _hx0 = float(_hp_d.get("x0_clean") if _hp_d.get("x0_clean") is not None else (_hp_d.get("x0") or 0.0))
            _hx1 = float(_hp_d.get("x1_clean") if _hp_d.get("x1_clean") is not None else (_hp_d.get("x1") or 0.0))
            _hy0 = float(_hp_d.get("y0_clean") if _hp_d.get("y0_clean") is not None else (_hp_d.get("y0") or 0.0))
            _hy1 = float(_hp_d.get("y1_clean") if _hp_d.get("y1_clean") is not None else (_hp_d.get("y1") or (_hy0 + 2.0 * _sp_d)))
            if (_hx1 - _hx0) < 4.5 * _sp_d:
                continue
            _sym_d = "<" if str(_hp_d.get("type") or "") == "crescendo" else ">"
            corridor_d_items.append({
                "id": f"{j.unit_key}_{_hp_d.get('id', 'W')}",
                "kind": "hairpin",
                "image_path": _src_d,
                "crop_box": (_hx0 - 2.5 * _sp_d, _hy0 - 2.0 * _sp_d, _hx1 + 2.5 * _sp_d, _hy1 + 2.0 * _sp_d),
                "label": f"{j.unit_key} {_hp_d.get('id', 'W')} ({_hp_d.get('side', 'below')}) 发夹开口方向核对 候:{_sym_d}",
            })
        for _oc_d in (octaves_by_uk.get(j.unit_key) or []):
            _ox0 = float(_oc_d.get("x0") or 0.0)
            _ox1 = float(_oc_d.get("x1") or 0.0)
            _oy0 = float(_oc_d.get("y0") or 0.0)
            _oy1 = float(_oc_d.get("y1") or (_oy0 + 2.5 * _sp_d))
            if (_ox1 - _ox0) < 3.0 * _sp_d:
                continue
            corridor_d_items.append({
                "id": f"{j.unit_key}_{_oc_d.get('id', 'O')}",
                "kind": "octave",
                "image_path": _src_d,
                "crop_box": (_ox0 - 2.0 * _sp_d, _oy0 - 1.5 * _sp_d, _ox1 + 3.0 * _sp_d, _oy1 + 2.2 * _sp_d),
                "label": f"{j.unit_key} {_oc_d.get('id', 'O')} ({_oc_d.get('label', '8va')}) 虚线末端折钩核对",
            })
    corridor_d_sheets: list[dict[str, Any]] = []
    if corridor_d_items:
        try:
            from app.step4_omr.vision_crops import render_level_d_corridor_sheets

            corridor_d_sheets = render_level_d_corridor_sheets(corridor_d_items, span_dir)
        except Exception:
            corridor_d_sheets = []

    plates: list[dict[str, Any]] = []
    for pl in raw_plates:
        pl_units = [unit_meta_by_uk[uk] for uk in (pl.get("unit_keys") or []) if uk in unit_meta_by_uk]
        pl_rec = dict(pl)
        pl_rec["units"] = pl_units
        # Keep backward-compatible flat fields for single-unit grand-staff plates
        if len(pl_units) == 1:
            pl_rec["unit_key"] = pl_units[0]["unit_key"]
            pl_rec["note_index_lines"] = pl_units[0]["note_index_lines"]
            pl_rec["missing_hints"] = pl_units[0]["missing_hints"]
        plates.append(pl_rec)

    manifest_p = task_dir / "spanner_manifest.json"
    hairpin_checklist: list[str] = []
    octave_checklist: list[str] = []
    dynamics_checklist: list[str] = []
    curve_checklist: list[str] = []
    words_checklist: list[str] = []
    for pl_i, pl in enumerate(plates, start=1):
        for u_m in (pl.get("units") or []):
            for h in (u_m.get("hairpin_candidates") or []):
                sym = "<" if h.get("type") == "crescendo" else ">"
                pl_s = str(h.get("placement") or h.get("side") or "below")
                hairpin_checklist.append(
                    f"Plate#{pl_i} {h['unit_key']} {h['id']}:{sym} ({pl_s}, staff={h.get('staff', 1)}) [M{h['start_m']}:v{h['start_voice']}#{h['start_idx']}->M{h['stop_m']}:v{h['stop_voice']}#{h['stop_idx']}]"
                )
            for oc in (u_m.get("octave_candidates") or []):
                octave_checklist.append(
                    f"Plate#{pl_i} {oc['unit_key']} {oc['id']}:{oc['label']} (shift_type={oc['shift_type']}, staff={oc.get('staff', 1)}) [M{oc['start_m']}:v{oc['start_voice']}#{oc['start_idx']}->M{oc['stop_m']}:v{oc['stop_voice']}#{oc['stop_idx']}]"
                )
            for dn in (u_m.get("dynamics_candidates") or []):
                dynamics_checklist.append(
                    f"Plate#{pl_i} {dn['unit_key']} {dn['id']}:{dn['value']} [M{dn['m']}:v{dn['voice']}#{dn['idx']}] (conf={dn['conf']})"
                )
            for cv in (u_m.get("curve_candidates") or []):
                curve_checklist.append(
                    f"Plate#{pl_i} {cv['unit_key']} {cv['id']}:{cv['kind']} [M{cv['start_m']}:v{cv['start_voice']}#{cv['start_idx']}->M{cv['stop_m']}:v{cv['stop_voice']}#{cv['stop_idx']}] (conf={cv['conf']})"
                )
            for wd in (u_m.get("words_candidates") or []):
                kind_hint = " (trill->ornaments:trill-mark)" if wd.get("is_trill") else ""
                words_checklist.append(
                    f"Plate#{pl_i} {wd['unit_key']} {wd['id']}:\"{wd['text']}\"{kind_hint} [M{wd['m']}:v{wd['voice']}#{wd['idx']}] (conf={wd['conf']})"
                )
    pages_present = sorted({int(p.get("page_no") or 0) for p in plates if int(p.get("page_no") or 0) > 0})
    page_batches = [
        {"page": pg, "plates": [i + 1 for i, p in enumerate(plates) if int(p.get("page_no") or 0) == pg]}
        for pg in pages_present
    ]
    out_doc = {
        "ok": True,
        "run_dir": str(run_dir),
        "mode": mode,
        "active_units_covered": len(active_jobs),
        "pages_present": pages_present,
        "page_batches": page_batches,
        "plates_count": len(plates),
        "dynamics_checklist": dynamics_checklist,
        "hairpin_checklist": hairpin_checklist,
        "octave_checklist": octave_checklist,
        "curve_checklist": curve_checklist,
        "words_checklist": words_checklist,
        "micro_zoom_checklist": mz_checklist,
        "micro_zoom_sheets": micro_zoom_sheets,
        "corridor_d_sheets": corridor_d_sheets,
        "patch_schema_hint": {
            "wedges": [{"unit_key": "p003_s03_u03", "start_m": 12, "start_voice": 1, "start_idx": 0, "stop_m": 12, "stop_voice": 1, "stop_idx": 6, "type": "crescendo", "staff": 1, "placement": "above"}],
            "slurs": [{"unit_key": "p003_s03_u03", "start_m": 12, "start_voice": 1, "start_idx": 0, "stop_m": 12, "stop_voice": 1, "stop_idx": 4}],
            "ties": [{"unit_key": "p003_s03_u03", "start_m": 12, "start_voice": 1, "start_idx": 1, "stop_m": 12, "stop_voice": 1, "stop_idx": 2}],
            "cross_bar_slurs": [{"unit_key": "p003_s03_u03", "start_m": 12, "start_voice": 1, "start_idx": 0, "stop_m": 13, "stop_voice": 1, "stop_idx": 6}],
            "cross_bar_ties": [{"unit_key": "p003_s04_u04", "from_m": 14, "to_m": 15, "voice": 5, "pitch": "Db2"}],
            "octave_shifts": [{"unit_key": "p003_s03_u03", "start_m": 12, "start_voice": 1, "start_idx": 0, "stop_m": 13, "stop_voice": 1, "stop_idx": 4, "shift_type": "down", "size": 8, "staff": 1}],
            "pedals": [{"unit_key": "p003_s03_u03", "start_m": 12, "start_voice": 5, "start_idx": 0, "stop_m": 13, "stop_voice": 5, "stop_idx": 5, "staff": 2}],
            "dynamics": [{"unit_key": "p003_s03_u03", "m": 12, "voice": 1, "idx": 0, "value": "mf", "staff": 1}],
            "words": [{"unit_key": "p003_s01_u01", "m": 1, "text": "Modéré.", "staff": 1}],
            "ornaments": [{"unit_key": "p003_s04_u04", "m": 15, "voice": 1, "idx": 0, "value": "trill-mark"}],  # 长波浪线颤音用 trill-start / trill-stop
            "articulations": [{"unit_key": "p003_s01_u01", "m": 4, "voice": 1, "idx": 0, "value": "tenuto"}],
            "accidental_fixes": [{"unit_key": "p006_s01_u01", "m": 1, "voice": 5, "idx": 5, "chord_pos": 0, "pitch": "E4", "accidental": "natural"}],
        },
        "plates": plates,
    }
    atomic_write_json(manifest_p, out_doc)
    ret_sp: dict[str, Any] = {
        "ok": True,
        "run_dir": str(run_dir),
        "mode": mode,
        "active_units_covered": len(active_jobs),
        "pages_present": pages_present,
        "page_batches": page_batches,
        "spanner_manifest_path": str(manifest_p),
        "plates_count": len(plates),
        "micro_zoom_sheets_count": len(micro_zoom_sheets),
        "micro_zoom_sheets": micro_zoom_sheets,
        "corridor_d_sheets_count": len(corridor_d_sheets),
        "corridor_d_sheets": corridor_d_sheets,
        "plates": [
            {
                "page_no": p.get("page_no"),
                "packing_mode": p["packing_mode"],
                "unit_keys": p["unit_keys"],
                "measures": p["measures"],
                "width_px": p["width_px"],
                "height_px": p["height_px"],
                "spanner_image_path": p["spanner_image_path"],
            }
            for p in plates
        ],
    }
    if len(pages_present) >= 3:
        ret_sp["multi_page_hint"] = (
            f"本次覆盖 {len(pages_present)} 页（{pages_present}），建议按 page_batches 逐页阅读 plates 并分批调用 spanner-apply（每次补丁合并写入不会覆盖前页），避免单轮塞入过多大图。"
        )
    return ret_sp


def cmd_spanner_apply(run_dir: Path, patch_input: str) -> dict[str, Any]:
    """Apply incremental spanner/expression overlay JSON onto already-saved agent_windows/*.json.
    STRICTLY READ-ONLY on pitches, accidentals, durations, tuplets, voices, and beats."""
    patch = _load_json_arg(patch_input)
    win_out_dir = run_dir / "step4_omr" / "agent_windows"
    if not win_out_dir.is_dir():
        raise FileNotFoundError(f"agent_windows not found in {run_dir}")

    # Load all saved window docs so patches can span across window boundaries seamlessly
    docs_by_path: dict[Path, dict[str, Any]] = {}
    # Map (unit_key, global_m) -> list of (path, measure_dict, focus_staff) so per-staff focus sub-windows route cleanly!
    m_lookup_uk: dict[tuple[str, int], list[tuple[Path, dict[str, Any], int | None]]] = {}
    m_lookup_gm: dict[int, list[tuple[Path, dict[str, Any], int | None]]] = {}
    for wf in sorted(win_out_dir.glob("*.json")):
        try:
            doc = json.loads(wf.read_text(encoding="utf-8"))
        except Exception:
            continue
        docs_by_path[wf] = doc
        uk_w = str(doc.get("unit_key") or "")
        fs_w = int(doc["focus_staff"]) if doc.get("focus_staff") is not None else None
        for mc in (doc.get("measures") or []):
            if isinstance(mc, dict) and mc.get("global_m") is not None:
                gm_v = int(mc["global_m"])
                m_lookup_uk.setdefault((uk_w, gm_v), []).append((wf, mc, fs_w))
                m_lookup_gm.setdefault(gm_v, []).append((wf, mc, fs_w))

    dirty_paths: set[Path] = set()

    def _find_measure(gm_v: int, unit_key: str | None = None, staff_hint: int | None = None) -> tuple[Path, dict[str, Any]] | None:
        cands = (m_lookup_uk.get((unit_key, gm_v)) or []) if unit_key else []
        if not cands:
            cands = m_lookup_gm.get(gm_v) or []
        if not cands:
            return None
        if staff_hint is not None and len(cands) > 1:
            for wf_c, mc_c, fs_c in cands:
                if fs_c == int(staff_hint):
                    return (wf_c, mc_c)
            for wf_c, mc_c, _ in cands:
                if any(int(v.get("default_staff") or 1) == int(staff_hint) for v in (mc_c.get("voices") or []) if isinstance(v, dict)):
                    return (wf_c, mc_c)
        return (cands[0][0], cands[0][1])

    def _find_voice_and_note(
        mc: dict[str, Any],
        voice_id: int | None,
        idx: int,
        staff_hint: int | None = None,
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        voices = [v for v in (mc.get("voices") or []) if isinstance(v, dict)]
        if not voices:
            return None, None
        target_v = None
        if voice_id is not None:
            target_v = next((v for v in voices if int(v.get("voice") or 1) == int(voice_id)), None)
        if target_v is None and staff_hint is not None:
            target_v = next((v for v in voices if int(v.get("default_staff") or 1) == int(staff_hint)), None)
        if target_v is None:
            target_v = voices[0]
        note_evs = [
            ev for ev in (target_v.get("events") or [])
            if isinstance(ev, dict) and str(ev.get("kind") or "note").lower() == "note" and not ev.get("chord")
        ]
        if not note_evs:
            # Fallback to any voice with notes on same staff
            for v2 in voices:
                if staff_hint is not None and int(v2.get("default_staff") or 1) != int(staff_hint):
                    continue
                ne2 = [
                    ev for ev in (v2.get("events") or [])
                    if isinstance(ev, dict) and str(ev.get("kind") or "note").lower() == "note" and not ev.get("chord")
                ]
                if ne2:
                    target_v, note_evs = v2, ne2
                    break
        if not note_evs:
            return target_v, None
        clamped = max(0, min(len(note_evs) - 1, int(idx)))
        return target_v, note_evs[clamped]

    counts = {
        "wedges": 0,
        "cross_bar_slurs": 0,
        "cross_bar_ties": 0,
        "octave_shifts": 0,
        "pedals": 0,
        "dynamics": 0,
        "words": 0,
        "ornaments": 0,
        "articulations": 0,
        "accidental_fixes": 0,
    }
    skipped_warnings: list[str] = []
    slur_touched_unit_staves: set[tuple[str, int]] = set()

    def _unpack_items_alias(b_in: dict[str, Any]) -> dict[str, Any]:
        """Accept agent-friendly {"items": [{"kind": "wedge"/"slur"/"dynamic"/"articulation"/..., ...}]}
        by unpacking into the canonical top-level lists so schema drift never silently drops patches."""
        raw_items = b_in.get("items")
        if not isinstance(raw_items, list) or not raw_items:
            return b_in
        out_b = dict(b_in)
        _kind_map = {
            "wedge": "wedges",
            "wedges": "wedges",
            "hairpin": "wedges",
            "slur": "slurs",
            "slurs": "slurs",
            "cross_bar_slur": "cross_bar_slurs",
            "tie": "ties",
            "ties": "ties",
            "cross_bar_tie": "cross_bar_ties",
            "octave_shift": "octave_shifts",
            "octave-shift": "octave_shifts",
            "octave": "octave_shifts",
            "pedal": "pedals",
            "pedals": "pedals",
            "dynamic": "dynamics",
            "dynamics": "dynamics",
            "word": "words",
            "words": "words",
            "ornament": "ornaments",
            "ornaments": "ornaments",
            "articulation": "articulations",
            "articulations": "articulations",
            "accidental": "accidental_fixes",
            "accidental_fix": "accidental_fixes",
            "accidental_fixes": "accidental_fixes",
        }
        for _it in raw_items:
            if not isinstance(_it, dict):
                continue
            _k = str(_it.get("kind") or _it.get("category") or "").strip().lower()
            _dest = _kind_map.get(_k)
            if _dest:
                out_b[_dest] = list(out_b.get(_dest) or []) + [_it]
        return out_b

    # Support either top-level lists or {"units": [{"unit_key": ..., "wedges": ...}]} or {"items": [...]}
    bundles: list[tuple[str | None, dict[str, Any]]] = []
    if isinstance(patch.get("units"), list):
        for u_item in patch["units"]:
            if isinstance(u_item, dict):
                bundles.append((str(u_item.get("unit_key") or "") or None, _unpack_items_alias(u_item)))
    bundles.append((str(patch.get("unit_key") or "") or None, _unpack_items_alias(patch)))
    patch_submitted_entries = sum(
        len(b.get(k) or [])
        for _, b in bundles
        for k in (
            "wedges", "slurs", "cross_bar_slurs", "ties", "cross_bar_ties",
            "octave_shifts", "pedals", "dynamics", "words", "ornaments",
            "articulations", "accidental_fixes", "items",
        )
        if isinstance(b.get(k), list)
    )

    # Pre-load spanner_manifest.json once so wedge placement defaults to above/below accurately even if omitted
    sm_doc_pre: dict[str, Any] | None = None
    hp_placement_lookup: dict[tuple[str, int, str], str] = {}
    hp_placement_by_uk: dict[tuple[str, str], str] = {}
    try:
        _sm_p_pre = _tasks_dir(run_dir) / "spanner_manifest.json"
        if _sm_p_pre.is_file():
            sm_doc_pre = json.loads(_sm_p_pre.read_text(encoding="utf-8"))
            for _pl_p in (sm_doc_pre.get("plates") or []):
                for _um_p in (_pl_p.get("units") or []):
                    for _hc_p in (_um_p.get("hairpin_candidates") or []):
                        _uk_h = str(_hc_p.get("unit_key") or "")
                        _sm_h = int(_hc_p.get("start_m") or 0)
                        _wt_h = str(_hc_p.get("type") or "").strip().lower()
                        _pl_h = str(_hc_p.get("placement") or _hc_p.get("side") or "").strip().lower()
                        if _uk_h and _wt_h in ("crescendo", "diminuendo") and _pl_h in ("above", "below"):
                            hp_placement_lookup.setdefault((_uk_h, _sm_h, _wt_h), _pl_h)
                            hp_placement_by_uk.setdefault((_uk_h, _wt_h), _pl_h)
    except Exception:
        sm_doc_pre = None

    def _first_present(obj: dict[str, Any], *keys: str) -> Any:
        for _k in keys:
            if obj.get(_k) is not None:
                return obj.get(_k)
        return None

    def _span_endpoints(obj: dict[str, Any], default_staff: int = 1, default_em_offset: int = 0) -> tuple[int, int, int, int, int, int | None, int | None]:
        st_h = int(_first_present(obj, "staff") or default_staff)
        sm_raw = _first_present(obj, "start_m", "from_m", "from_measure", "start_measure", "m", "measure", "global_m")
        sm = int(sm_raw or 0)
        em_raw = _first_present(obj, "stop_m", "to_m", "to_measure", "end_m", "end_measure", "stop_measure")
        em = int(em_raw) if em_raw is not None else (sm + default_em_offset)
        sv_raw = _first_present(obj, "start_voice", "from_voice", "voice")
        sv = int(sv_raw) if sv_raw is not None else (5 if st_h == 2 else 1)
        ev_raw = _first_present(obj, "stop_voice", "to_voice", "end_voice")
        ev = int(ev_raw) if ev_raw is not None else sv
        si_raw = _first_present(obj, "start_idx", "from_idx", "idx")
        ei_raw = _first_present(obj, "stop_idx", "to_idx", "end_idx")
        si = int(si_raw) if si_raw is not None else None
        ei = int(ei_raw) if ei_raw is not None else None
        return st_h, sm, em, sv, ev, si, ei

    next_slur_num = 5
    cleared_oct_keys: set[tuple[str | None, int, int]] = set()
    next_oct_num_by_uk_st: dict[tuple[str | None, int], int] = {}
    for uk_def, b in bundles:
        # 1. Wedges (hairpin crescendo / diminuendo)
        for w in (b.get("wedges") or []):
            if not isinstance(w, dict):
                continue
            uk = str(w.get("unit_key") or uk_def or "") or None
            st_h, sm, em, sv_id, ev_id, s_idx_opt, e_idx_opt = _span_endpoints(w, default_staff=1)
            wtype = str(w.get("type") or w.get("wedge_type") or "").strip().lower()
            if wtype in ("cresc", "crescendo", "<"):
                wtype = "crescendo"
            elif wtype in ("dim", "diminuendo", "decresc", "decrescendo", ">"):
                wtype = "diminuendo"
            else:
                continue
            pl_w = str(w.get("placement") or w.get("side") or "").strip().lower()
            if pl_w not in ("above", "below"):
                pl_w = (
                    hp_placement_lookup.get((uk or "", sm, wtype))
                    or hp_placement_by_uk.get((uk or "", wtype))
                    or "below"
                )
            s_idx = s_idx_opt if s_idx_opt is not None else 0
            e_idx = e_idx_opt if e_idx_opt is not None else 999
            r_s = _find_measure(sm, uk, st_h)
            r_e = _find_measure(em, uk, st_h)
            if not r_s or not r_e:
                skipped_warnings.append(f"wedge M{sm}-M{em}: measure not found")
                continue
            _, ev_s = _find_voice_and_note(r_s[1], sv_id, s_idx, st_h)
            _, ev_e = _find_voice_and_note(r_e[1], ev_id, e_idx, st_h)
            if not ev_s or not ev_e:
                skipped_warnings.append(f"wedge M{sm}-M{em}: target note not found")
                continue
            # Guard against 0-length wedges on a single note (never stretch across the bar and never blindly guess
            # accent vs tenuto: single-note short marks are zoomed in micro_zoom_sheets for explicit articulations).
            if sm == em and ev_s is ev_e:
                skipped_warnings.append(
                    f"wedge M{sm} idx={s_idx}: 0-length {wtype} skipped (请对照 micro_zoom_sheets 确认是 accent > 还是 tenuto -，写入 articulations)"
                )
                continue
            db_s = ev_s.setdefault("directions_before", [])
            existing_w = next(
                (d for d in db_s if isinstance(d, dict) and d.get("type") == "wedge" and d.get("wedge_type") in ("crescendo", "diminuendo")),
                None,
            )
            if existing_w is not None:
                # Allow flipping wedge direction (e.g. diminuendo -> crescendo) or upgrading placement in place!
                changed_w = False
                if existing_w.get("wedge_type") != wtype:
                    existing_w["wedge_type"] = wtype
                    changed_w = True
                if pl_w in ("above", "below") and existing_w.get("placement") != pl_w:
                    existing_w["placement"] = pl_w
                    for _de in (ev_e.get("directions_after") or []):
                        if isinstance(_de, dict) and _de.get("type") == "wedge" and _de.get("wedge_type") == "stop":
                            _de["placement"] = pl_w
                    changed_w = True
                if changed_w:
                    dirty_paths.add(r_s[0])
                    dirty_paths.add(r_e[0])
                    counts["wedges"] += 1
                continue
            db_s.append({"type": "wedge", "wedge_type": wtype, "staff": st_h, "placement": pl_w})
            da_e = ev_e.setdefault("directions_after", [])
            da_e.append({"type": "wedge", "wedge_type": "stop", "staff": st_h, "placement": pl_w})
            dirty_paths.add(r_s[0])
            dirty_paths.add(r_e[0])
            counts["wedges"] += 1

        # 2. Intra-bar or cross-bar phrasing slurs (deduped)
        for sl in (b.get("cross_bar_slurs") or []) + (b.get("slurs") or []):
            if not isinstance(sl, dict):
                continue
            uk = str(sl.get("unit_key") or uk_def or "") or None
            st_h, sm, em, vid, _, s_idx_opt, e_idx_opt = _span_endpoints(sl, default_staff=1)
            s_idx = s_idx_opt if s_idx_opt is not None else 0
            e_idx = e_idx_opt if e_idx_opt is not None else 999
            r_s = _find_measure(sm, uk, st_h)
            r_e = _find_measure(em, uk, st_h)
            if not r_s or not r_e:
                skipped_warnings.append(f"slur M{sm}-M{em}: measure not found")
                continue
            v_s, ev_s = _find_voice_and_note(r_s[1], vid, s_idx, st_h)
            # Keep same voice id across start/stop so MusicXML slur sanitizer pairs cleanly!
            same_vid = int(v_s.get("voice") or vid) if v_s else vid
            _, ev_e = _find_voice_and_note(r_e[1], same_vid, e_idx, st_h)
            if not ev_s or not ev_e or ev_s is ev_e:
                skipped_warnings.append(f"slur M{sm}-M{em}: invalid start/stop note")
                continue
            _uk_sl_eff = uk or str(docs_by_path.get(r_s[0], {}).get("unit_key") or "")
            _st_sl_eff = int(v_s.get("default_staff") or st_h) if v_s else st_h
            if _uk_sl_eff:
                slur_touched_unit_staves.add((_uk_sl_eff, _st_sl_eff))
            # Skip ONLY if an existing slur actually connects ev_s directly to ev_e (same slur number
            # without closing earlier in between) — NEVER block a nested outer phrase slur (e.g. 0->15
            # wrapping inner 0->1 and 14->15)!
            _same_pair_exists = False
            _s_open_nums = {
                int(x.get("number") or 1)
                for x in (ev_s.get("slurs") or [])
                if isinstance(x, dict) and str(x.get("type") or "").strip().lower() == "start"
            }
            _e_close_nums = {
                int(x.get("number") or 1)
                for x in (ev_e.get("slurs") or [])
                if isinstance(x, dict) and str(x.get("type") or "").strip().lower() == "stop"
            }
            _shared_nums = _s_open_nums & _e_close_nums
            if _shared_nums:
                if r_s[0] == r_e[0] and r_s[1] is r_e[1] and v_s is not None:
                    _vevs_chk = v_s.get("events") or []
                    _pos_s = next((idx_k for idx_k, ee_k in enumerate(_vevs_chk) if ee_k is ev_s), -1)
                    _pos_e = next((idx_k for idx_k, ee_k in enumerate(_vevs_chk) if ee_k is ev_e), -1)
                    if 0 <= _pos_s < _pos_e:
                        for _cand_n in _shared_nums:
                            # If _cand_n did NOT close between _pos_s and _pos_e, then _pos_s->_pos_e is already paired
                            _closed_early = any(
                                isinstance(x, dict)
                                and str(x.get("type") or "").strip().lower() == "stop"
                                and int(x.get("number") or 1) == _cand_n
                                for _mid_ev in _vevs_chk[_pos_s + 1 : _pos_e]
                                for x in (_mid_ev.get("slurs") or [])
                            )
                            if not _closed_early:
                                _same_pair_exists = True
                                break
                else:
                    # Cross-bar: check if same number already starts at ev_s and stops at ev_e
                    _same_pair_exists = True
            if _same_pair_exists:
                continue
            _used_nums_here = (
                {int(x.get("number") or 1) for x in (ev_s.get("slurs") or []) if isinstance(x, dict)}
                | {int(x.get("number") or 1) for x in (ev_e.get("slurs") or []) if isinstance(x, dict)}
            )
            sl_num = next((n_c for n_c in (5, 6, 2, 3, 4, 1) if n_c not in _used_nums_here), next_slur_num)
            next_slur_num = 5 if next_slur_num >= 6 else next_slur_num + 1
            ev_s.setdefault("slurs", []).append({"type": "start", "number": sl_num})
            ev_e.setdefault("slurs", []).append({"type": "stop", "number": sl_num})
            dirty_paths.add(r_s[0])
            dirty_paths.add(r_e[0])
            counts["cross_bar_slurs"] += 1

        # 3. Intra-bar or cross-bar ties (supports BOTH index-based chord-aware ties AND legacy pitch-based cross_bar_ties)
        def _find_onset_group(mc_o: dict[str, Any], voice_o: int, idx_o: int, staff_o: int = 1) -> list[dict[str, Any]]:
            v_hit, ev_head = _find_voice_and_note(mc_o, voice_o, idx_o, staff_o)
            if not v_hit or not ev_head:
                return []
            evs_all = [e for e in (v_hit.get("events") or []) if isinstance(e, dict)]
            grp_out: list[dict[str, Any]] = []
            found_head = False
            for e in evs_all:
                if e is ev_head:
                    found_head = True
                    grp_out.append(e)
                    continue
                if found_head:
                    if str(e.get("kind") or "note").lower() == "note" and e.get("chord"):
                        grp_out.append(e)
                    else:
                        break
            return grp_out

        for ti in (b.get("ties") or []) + (b.get("cross_bar_ties") or []):
            if not isinstance(ti, dict):
                continue
            uk = str(ti.get("unit_key") or uk_def or "") or None
            _has_idx = _first_present(ti, "start_idx", "from_idx", "idx") is not None
            st_h, fm, tm, vid, ev_id, s_idx_opt, e_idx_opt = _span_endpoints(ti, default_staff=1, default_em_offset=(0 if _has_idx else 1))
            r_f = _find_measure(fm, uk, st_h)
            r_t = _find_measure(tm, uk, st_h)
            if not r_f or not r_t:
                continue
            if s_idx_opt is not None and e_idx_opt is not None:
                s_grp = _find_onset_group(r_f[1], vid, s_idx_opt, st_h)
                e_grp = _find_onset_group(r_t[1], ev_id, e_idx_opt, st_h)
                if not s_grp or not e_grp or s_grp[0] is e_grp[0]:
                    continue
                target_p_opt = str(ti.get("pitch") or "").strip().upper()
                e_by_p: dict[str, dict[str, Any]] = {}
                for ee in e_grp:
                    ep = str(ee.get("pitch") or "").strip().upper()
                    if ep:
                        e_by_p.setdefault(ep, ee)
                tied_any = False
                for se in s_grp:
                    sp_k = str(se.get("pitch") or "").strip().upper()
                    if not sp_k or (target_p_opt and sp_k != target_p_opt):
                        continue
                    mate = e_by_p.get(sp_k)
                    if mate is None:
                        continue
                    if "start" not in [str(x).lower() for x in (se.get("ties") or [])]:
                        se.setdefault("ties", []).append("start")
                        tied_any = True
                    if "stop" not in [str(x).lower() for x in (mate.get("ties") or [])]:
                        mate.setdefault("ties", []).append("stop")
                        tied_any = True
                if tied_any:
                    dirty_paths.add(r_f[0])
                    dirty_paths.add(r_t[0])
                    counts["cross_bar_ties"] += 1
            else:
                target_p = str(ti.get("pitch") or "").strip()
                if not target_p:
                    continue
                v_f = next((v for v in (r_f[1].get("voices") or []) if isinstance(v, dict) and int(v.get("voice") or 1) == vid), None)
                v_t = next((v for v in (r_t[1].get("voices") or []) if isinstance(v, dict) and int(v.get("voice") or 1) == vid), None)
                if not v_f or not v_t:
                    continue
                cand_f = [e for e in (v_f.get("events") or []) if isinstance(e, dict) and str(e.get("pitch") or "").strip() == target_p]
                cand_t = [e for e in (v_t.get("events") or []) if isinstance(e, dict) and str(e.get("pitch") or "").strip() == target_p]
                if not cand_f or not cand_t:
                    continue
                ef, et = cand_f[-1], cand_t[0]
                if "start" not in [str(x).lower() for x in (ef.get("ties") or [])]:
                    ef.setdefault("ties", []).append("start")
                if "stop" not in [str(x).lower() for x in (et.get("ties") or [])]:
                    et.setdefault("ties", []).append("stop")
                dirty_paths.add(r_f[0])
                dirty_paths.add(r_t[0])
                counts["cross_bar_ties"] += 1

        # 4. Octave shifts (8va/8vb) — replaces rough Step 4a octave tags on the touched (unit, staff, measures)
        for oc in (b.get("octave_shifts") or []):
            if not isinstance(oc, dict):
                continue
            uk = str(oc.get("unit_key") or uk_def or "") or None
            st_h, sm, em, vid, ev_id, s_idx_opt, e_idx_opt = _span_endpoints(oc, default_staff=1)
            sh_t = str(oc.get("shift_type") or "down").strip().lower()
            if sh_t not in ("down", "up"):
                continue
            sz = int(oc.get("size") or 8)
            r_s = _find_measure(sm, uk, st_h)
            r_e = _find_measure(em, uk, st_h)
            if not r_s or not r_e:
                continue
            # Clear pre-existing Step 4a rough octave_shift tags once per (uk, staff, gm) in [sm..em]
            # so Step 4b's R2-ruler-verified endpoints cleanly replace mis-indexed Step 4a tags.
            for _gm_cl in range(min(sm, em), max(sm, em) + 1):
                _ck_o = (uk, st_h, _gm_cl)
                if _ck_o in cleared_oct_keys:
                    continue
                cleared_oct_keys.add(_ck_o)
                _r_cl = _find_measure(_gm_cl, uk, st_h)
                if not _r_cl:
                    continue
                _p_cl, _m_cl = _r_cl
                _did_cl = False
                def _strip_oct_list(dl: list[Any]) -> tuple[list[Any], bool]:
                    out_l: list[Any] = []
                    ch = False
                    for _d0 in dl:
                        if (
                            isinstance(_d0, dict)
                            and str(_d0.get("type") or "").lower() in ("octave_shift", "octave-shift")
                            and int(_d0.get("staff") or st_h) == st_h
                            and str(_d0.get("shift_type") or "").strip().lower() in (sh_t, "stop")
                        ):
                            ch = True
                            continue
                        out_l.append(_d0)
                    return out_l, ch
                for _dk_cl in ("header_directions", "directions"):
                    if isinstance(_m_cl.get(_dk_cl), list):
                        _nl, _ch = _strip_oct_list(_m_cl[_dk_cl])
                        if _ch:
                            _m_cl[_dk_cl] = _nl
                            _did_cl = True
                for _v_cl in (_m_cl.get("voices") or []):
                    if not isinstance(_v_cl, dict):
                        continue
                    for _e_cl in (_v_cl.get("events") or []):
                        if not isinstance(_e_cl, dict):
                            continue
                        for _dk_cl in ("directions_before", "directions_after", "directions"):
                            if isinstance(_e_cl.get(_dk_cl), list):
                                _nl, _ch = _strip_oct_list(_e_cl[_dk_cl])
                                if _ch:
                                    _e_cl[_dk_cl] = _nl
                                    _did_cl = True
                if _did_cl:
                    dirty_paths.add(_p_cl)
            _, ev_s = _find_voice_and_note(r_s[1], vid, s_idx_opt if s_idx_opt is not None else 0, st_h)
            _, ev_e = _find_voice_and_note(r_e[1], ev_id, e_idx_opt if e_idx_opt is not None else 999, st_h)
            if not ev_s or not ev_e:
                continue
            db_os = ev_s.setdefault("directions_before", [])
            _oc_num = next_oct_num_by_uk_st.get((uk, st_h), 0) + 1
            next_oct_num_by_uk_st[(uk, st_h)] = _oc_num
            _oc_pl = "below" if sh_t == "up" else "above"
            db_os.append({"type": "octave_shift", "shift_type": sh_t, "size": sz, "number": _oc_num, "staff": st_h, "placement": _oc_pl})
            ev_e.setdefault("directions_after", []).append({"type": "octave_shift", "shift_type": "stop", "size": sz, "number": _oc_num, "staff": st_h, "placement": _oc_pl})
            dirty_paths.add(r_s[0])
            dirty_paths.add(r_e[0])
            counts["octave_shifts"] += 1

        # 5. Pedals
        for pd in (b.get("pedals") or []):
            if not isinstance(pd, dict):
                continue
            uk = str(pd.get("unit_key") or uk_def or "") or None
            st_h, sm, em, vid, ev_id, s_idx_opt, e_idx_opt = _span_endpoints(pd, default_staff=2)
            r_s = _find_measure(sm, uk, st_h)
            r_e = _find_measure(em, uk, st_h)
            if not r_s or not r_e:
                continue
            _, ev_s = _find_voice_and_note(r_s[1], vid, s_idx_opt if s_idx_opt is not None else 0, st_h)
            _, ev_e = _find_voice_and_note(r_e[1], ev_id, e_idx_opt if e_idx_opt is not None else 999, st_h)
            if not ev_s or not ev_e:
                continue
            ev_s.setdefault("directions_before", []).append({"type": "pedal", "pedal_type": "start", "staff": st_h})
            ev_e.setdefault("directions_after", []).append({"type": "pedal", "pedal_type": "stop", "staff": st_h})
            dirty_paths.add(r_s[0])
            dirty_paths.add(r_e[0])
            counts["pedals"] += 1

        # 6. Dynamics
        for dy in (b.get("dynamics") or []):
            if not isinstance(dy, dict):
                continue
            uk = str(dy.get("unit_key") or uk_def or "") or None
            gm_v = int(dy.get("m") or dy.get("global_m") or dy.get("start_m") or 0)
            val = str(dy.get("value") or dy.get("text") or "").strip()
            st_h = int(dy.get("staff") or 1)
            r_m = _find_measure(gm_v, uk, st_h)
            if not r_m or not val:
                continue
            _dy_idx = dy.get("idx") if dy.get("idx") is not None else dy.get("start_idx")
            _dy_vc = dy.get("voice") if dy.get("voice") is not None else dy.get("start_voice")
            _, ev_t = _find_voice_and_note(r_m[1], _dy_vc, int(_dy_idx or 0), st_h)
            if not ev_t:
                continue
            existing_dyns = {
                str(d.get("value") or "").strip().lower()
                for dk in ("header_directions", "directions")
                for d in (r_m[1].get(dk) or [])
                if isinstance(d, dict) and d.get("type") == "dynamics"
            } | {
                str(d.get("value") or "").strip().lower()
                for d in (ev_t.get("directions_before") or [])
                if isinstance(d, dict) and d.get("type") == "dynamics"
            }
            # Also dedup grand-staff shared dynamics at measure start (e.g. `p` on S1 duplicating `mp` on S2!)
            if int(_dy_idx or 0) <= 1:
                for _v_dy in (r_m[1].get("voices") or []):
                    _ne_dy = [
                        e for e in (_v_dy.get("events") or [])
                        if isinstance(e, dict) and str(e.get("kind") or "note").lower() == "note" and not e.get("chord")
                    ]
                    if _ne_dy:
                        for _d_dy in (_ne_dy[0].get("directions_before") or []):
                            if isinstance(_d_dy, dict) and _d_dy.get("type") == "dynamics":
                                existing_dyns.add(str(_d_dy.get("value") or "").strip().lower())
            val_l = val.lower()
            # If the target note ALREADY carries a different dynamic (e.g. Step 3 misread mp as mf) and Step 4
            # explicitly sends a correction on this exact note, replace it in place instead of stacking both!
            existing_on_ev = [
                d for d in (ev_t.get("directions_before") or [])
                if isinstance(d, dict) and d.get("type") == "dynamics"
            ]
            if existing_on_ev:
                if any(str(d.get("value") or "").strip().lower() == val_l for d in existing_on_ev):
                    continue
                if len(existing_on_ev) == 1:
                    existing_on_ev[0]["value"] = val
                    dirty_paths.add(r_m[0])
                    counts["dynamics"] += 1
                    continue
            if val_l in existing_dyns:
                continue
            if val_l in ("p", "f") and any(ed in (f"m{val_l}", f"{val_l}{val_l}", f"s{val_l}", f"{val_l}p", f"{val_l}f") for ed in existing_dyns):
                continue
            ev_t.setdefault("directions_before", []).append({"type": "dynamics", "value": val, "staff": st_h})
            dirty_paths.add(r_m[0])
            counts["dynamics"] += 1

        # 7. Words / expressions (supports both measure-head AND mid-bar note-attached idx/voice)
        for wd in (b.get("words") or []):
            if not isinstance(wd, dict):
                continue
            uk = str(wd.get("unit_key") or uk_def or "") or None
            gm_v = int(wd.get("m") or wd.get("global_m") or wd.get("start_m") or 0)
            txt = str(wd.get("text") or wd.get("value") or "").strip()
            st_h = int(wd.get("staff") or 1)
            r_m = _find_measure(gm_v, uk, st_h)
            if not r_m or not txt:
                continue
            _wd_idx = wd.get("idx") if wd.get("idx") is not None else wd.get("start_idx")
            _wd_vc = wd.get("voice") if wd.get("voice") is not None else wd.get("start_voice")
            if _wd_idx is not None and int(_wd_idx or 0) > 0:
                _, ev_w = _find_voice_and_note(r_m[1], _wd_vc, int(_wd_idx), st_h)
                if ev_w is not None:
                    dbs = ev_w.setdefault("directions_before", [])
                    if not any(isinstance(d, dict) and d.get("type") == "words" and str(d.get("text") or d.get("value") or "").strip().lower() == txt.lower() for d in dbs):
                        dbs.append({"type": "words", "text": txt, "staff": st_h})
                        dirty_paths.add(r_m[0])
                        counts["words"] += 1
                    continue
            hds = r_m[1].setdefault("header_directions", [])
            if any(isinstance(d, dict) and d.get("type") == "words" and str(d.get("text") or d.get("value") or "").strip().lower() == txt.lower() for d in hds):
                continue
            hds.append({"type": "words", "text": txt, "staff": st_h})
            dirty_paths.add(r_m[0])
            counts["words"] += 1

        # 8. Ornaments (trill-mark, trill-start/stop, wavy-line-start/stop, mordent, turn, etc.)
        for orn in (b.get("ornaments") or []):
            if not isinstance(orn, dict):
                continue
            uk = str(orn.get("unit_key") or uk_def or "") or None
            gm_v = int(orn.get("m") or orn.get("global_m") or orn.get("start_m") or 0)
            val = str(orn.get("value") or "").strip().lower()
            if val == "trill":
                val = "trill-mark"
            r_m = _find_measure(gm_v, uk, st_h)
            if not r_m or not val:
                continue
            _, ev_t = _find_voice_and_note(r_m[1], orn.get("voice"), int(orn.get("idx") or 0), orn.get("staff"))
            if not ev_t:
                continue
            if val in ("trill-start", "trill_start", "trill-stop", "trill_stop", "trill-single", "trill_single"):
                t_mode = val.replace("_", "-").split("-")[-1]
                if ev_t.get("trill") != t_mode:
                    ev_t["trill"] = t_mode
                    dirty_paths.add(r_m[0])
                    counts["ornaments"] += 1
                continue
            if val in ("wavy-line-start", "wavy_line_start", "wavy-line-stop", "wavy_line_stop", "wavy-line-continue", "wavy_line_continue"):
                w_mode = val.replace("_", "-").split("-")[-1]
                if ev_t.get("wavy_line") != w_mode:
                    ev_t["wavy_line"] = w_mode
                    dirty_paths.add(r_m[0])
                    counts["ornaments"] += 1
                continue
            ol = ev_t.setdefault("ornaments", [])
            if val not in [str(x).strip().lower() for x in ol]:
                ol.append(val)
                dirty_paths.add(r_m[0])
                counts["ornaments"] += 1

        # 9. Articulations (tenuto, accent, staccato, fermata, etc.)
        for ar in (b.get("articulations") or []):
            if not isinstance(ar, dict):
                continue
            uk = str(ar.get("unit_key") or uk_def or "") or None
            gm_v = int(ar.get("m") or ar.get("global_m") or ar.get("start_m") or 0)
            val = str(ar.get("value") or ar.get("type") or "").strip().lower()
            st_ar = ar.get("staff")
            r_m = _find_measure(gm_v, uk, int(st_ar) if st_ar is not None else None)
            if not r_m or not val:
                continue
            _ar_vc = ar.get("voice") if ar.get("voice") is not None else ar.get("start_voice")
            _ar_idx = ar.get("idx") if ar.get("idx") is not None else ar.get("start_idx")
            _, ev_t = _find_voice_and_note(r_m[1], _ar_vc, int(_ar_idx or 0), st_ar)
            if not ev_t:
                continue
            al = ev_t.setdefault("articulations", [])
            if val not in [str(x).strip().lower() for x in al]:
                al.append(val)
                dirty_paths.add(r_m[0])
                counts["articulations"] += 1

        # 10. Accidental / split-unison chord micro-fixes from Step 4 micro-zoom sheet:
        # Strictly preserves rhythm/voice; allows accidental change on same letter+octave, OR ±1 diatonic step
        # ONLY when repairing a duplicate-pitch chord note (e.g. E#4+E#4 -> D4 natural + E#4)!
        _diat_order_af = {"C": 0, "D": 1, "E": 2, "F": 3, "G": 4, "A": 5, "B": 6}
        for af in (b.get("accidental_fixes") or []):
            if not isinstance(af, dict):
                continue
            uk = str(af.get("unit_key") or uk_def or "") or None
            gm_v = int(af.get("m") or af.get("global_m") or af.get("start_m") or 0)
            st_af = af.get("staff")
            r_m = _find_measure(gm_v, uk, int(st_af) if st_af is not None else None)
            if not r_m:
                continue
            _af_vc = af.get("voice") if af.get("voice") is not None else af.get("start_voice")
            _af_idx = af.get("idx") if af.get("idx") is not None else af.get("start_idx")
            grp_af = _find_onset_group(r_m[1], int(_af_vc or 1), int(_af_idx or 0), int(st_af or 1))
            if not grp_af:
                continue
            c_pos = int(af.get("chord_pos") or 0)
            target_ev = grp_af[max(0, min(len(grp_af) - 1, c_pos))]
            new_p = str(af.get("pitch") or "").strip()
            new_acc = str(af.get("accidental") or "").strip().lower()
            old_p = str(target_ev.get("pitch") or "").strip()
            m_old = re.fullmatch(r"([A-Ga-g])[#b]*(-?\d+)", old_p)
            m_new = re.fullmatch(r"([A-Ga-g])[#b]*(-?\d+)", new_p) if new_p else None
            changed_af = False
            if m_old and m_new:
                _d_old = int(m_old.group(2)) * 7 + _diat_order_af[m_old.group(1).upper()]
                _d_new = int(m_new.group(2)) * 7 + _diat_order_af[m_new.group(1).upper()]
                _same_diat = (_d_old == _d_new)
                _dup_in_grp = (
                    len(grp_af) >= 2
                    and sum(1 for _ge in grp_af if str(_ge.get("pitch") or "").strip().upper() == old_p.upper()) >= 2
                )
                if _same_diat or (_dup_in_grp and abs(_d_new - _d_old) == 1):
                    if target_ev.get("pitch") != new_p:
                        target_ev["pitch"] = new_p
                        changed_af = True
            if new_acc in ("sharp", "flat", "natural", "double-sharp", "flat-flat"):
                if target_ev.get("accidental") != new_acc:
                    target_ev["accidental"] = new_acc
                    changed_af = True
            if changed_af:
                # If this note shares a notehead with a paired melody/accompaniment voice on the same staff
                # (e.g. derived stem_both v1 + fast v2) at the exact same onset and old pitch, sync its pitch too!
                _tgt_st_af = int(target_ev.get("staff") or (st_af or 1))
                _tgt_vc_af = int(_af_vc or 1)
                if new_p and old_p and new_p != old_p and _tgt_st_af == 1 and _tgt_vc_af in (1, 2):
                    _other_vc = 1 if _tgt_vc_af == 2 else 2
                    def _ev_q_af(e_x: dict[str, Any]) -> float:
                        qv = float(_DUR_Q_MAP.get(str(e_x.get("type") or "").lower(), 0.25))
                        dn = int(e_x.get("dots") or 0)
                        if dn == 1:
                            qv *= 1.5
                        elif dn == 2:
                            qv *= 1.75
                        tpx = e_x.get("tuplet")
                        if isinstance(tpx, dict) and int(tpx.get("actual") or 0) > 0 and int(tpx.get("normal") or 0) > 0:
                            qv *= float(tpx["normal"]) / float(tpx["actual"])
                        return qv
                    _tgt_onset_q: float | None = None
                    for _vv_af in (r_m[1].get("voices") or []):
                        if int(_vv_af.get("voice") or 1) == _tgt_vc_af:
                            _t_acc = 0.0
                            for _ee_af in (_vv_af.get("events") or []):
                                if _ee_af is target_ev:
                                    _tgt_onset_q = _t_acc
                                    break
                                if not _ee_af.get("chord") and not _ee_af.get("grace"):
                                    _t_acc += _ev_q_af(_ee_af)
                            break
                    if _tgt_onset_q is not None:
                        for _vv_oth in (r_m[1].get("voices") or []):
                            if int(_vv_oth.get("voice") or 1) == _other_vc:
                                _t_o = 0.0
                                for _ee_o in (_vv_oth.get("events") or []):
                                    if _ee_o.get("kind") == "note" and not _ee_o.get("grace"):
                                        if abs(_t_o - _tgt_onset_q) <= 0.02 and str(_ee_o.get("pitch") or "").strip().upper() == old_p.upper():
                                            _ee_o["pitch"] = new_p
                                    if not _ee_o.get("chord") and not _ee_o.get("grace"):
                                        _t_o += _ev_q_af(_ee_o)
                                break
                dirty_paths.add(r_m[0])
                counts["accidental_fixes"] += 1

    # Auto-recover high-confidence intra-bar slurs from spanner_manifest.json per (unit_key, staff):
    # - Uses per-interval overlap check (instead of skipping the whole voice!) so disjoint high-conf slurs
    #   like M2 S2 v5 #0->#4 (conf=0.96) are rescued cleanly while overlapping/tangled layers (like M4 S1) stay blocked!
    auto_recovered_slurs = 0
    try:
        sm_auto = sm_doc_pre
        if sm_auto is None:
            _sm_auto_p = _tasks_dir(run_dir) / "spanner_manifest.json"
            if _sm_auto_p.is_file():
                sm_auto = json.loads(_sm_auto_p.read_text(encoding="utf-8"))
        if sm_auto is not None:
            _min_slur_conf = 0.75 if counts["cross_bar_slurs"] == 0 else 0.80
            for _pl_a in (sm_auto.get("plates") or []):
                for _u_a in (_pl_a.get("units") or []):
                    _uk_a = str(_u_a.get("unit_key") or "")
                    for _cv_a in (_u_a.get("curve_candidates") or []):
                        if not isinstance(_cv_a, dict):
                            continue
                        if str(_cv_a.get("kind") or "").strip().lower() != "slur":
                            continue
                        if float(_cv_a.get("conf") or 0.0) < _min_slur_conf:
                            continue
                        _sm_a = int(_cv_a.get("start_m") or 0)
                        _em_a = int(_cv_a.get("stop_m") or _sm_a)
                        if _sm_a <= 0 or _sm_a != _em_a:
                            continue
                        _sv_a = int(_cv_a.get("start_voice") or 1)
                        _si_a = int(_cv_a.get("start_idx") or 0)
                        _ei_a = int(_cv_a.get("stop_idx") or 0)
                        _st_a = int(_cv_a.get("staff") or (2 if _sv_a >= 5 else 1))
                        if _ei_a <= _si_a:
                            continue
                        if _uk_a and (_uk_a, _st_a) in slur_touched_unit_staves:
                            continue
                        _r_a = _find_measure(_sm_a, _uk_a or None, _st_a)
                        if not _r_a:
                            continue
                        _v_a, _evs_a = _find_voice_and_note(_r_a[1], _sv_a, _si_a, _st_a)
                        _same_va = int(_v_a.get("voice") or _sv_a) if _v_a else _sv_a
                        _, _eve_a = _find_voice_and_note(_r_a[1], _same_va, _ei_a, _st_a)
                        if not _evs_a or not _eve_a or _evs_a is _eve_a:
                            continue
                        # Per-interval overlap check against existing slurs on this voice:
                        # compute onset-index intervals of existing slurs on _v_a and skip ONLY if [_si_a, _ei_a] overlaps!
                        _overlaps_existing_slur = False
                        if _v_a:
                            _v_heads = [
                                ev_x for ev_x in (_v_a.get("events") or [])
                                if isinstance(ev_x, dict) and str(ev_x.get("kind") or "note").lower() == "note" and not ev_x.get("chord")
                            ]
                            _open_sl_by_num: dict[int, int] = {}
                            _existing_intervals: list[tuple[int, int]] = []
                            for _oi_x, _ev_x in enumerate(_v_heads):
                                for _sl_x in (_ev_x.get("slurs") or []):
                                    _slt = str(_sl_x.get("type") if isinstance(_sl_x, dict) else _sl_x).strip().lower()
                                    _sln = int(_sl_x.get("number") or 1) if isinstance(_sl_x, dict) else 1
                                    if _slt == "start":
                                        _open_sl_by_num[_sln] = _oi_x
                                    elif _slt == "stop":
                                        _st_pos = _open_sl_by_num.pop(_sln, None)
                                        if _st_pos is not None:
                                            _existing_intervals.append((_st_pos, _oi_x))
                                        else:
                                            _existing_intervals.append((0, _oi_x))
                            for _un_s in _open_sl_by_num.values():
                                _existing_intervals.append((_un_s, max(_un_s, len(_v_heads) - 1)))
                            for _ex_s, _ex_e in _existing_intervals:
                                if not (_ei_a < _ex_s or _si_a > _ex_e):
                                    _overlaps_existing_slur = True
                                    break
                        if _overlaps_existing_slur:
                            continue
                        _has_sa = any(
                            (isinstance(x, dict) and x.get("type") == "start") or (isinstance(x, str) and x.strip().lower() == "start")
                            for x in (_evs_a.get("slurs") or [])
                        )
                        _has_ea = any(
                            (isinstance(x, dict) and x.get("type") == "stop") or (isinstance(x, str) and x.strip().lower() == "stop")
                            for x in (_eve_a.get("slurs") or [])
                        )
                        if _has_sa and _has_ea:
                            continue
                        _sl_n = next_slur_num
                        next_slur_num = 5 if next_slur_num >= 6 else next_slur_num + 1
                        _evs_a.setdefault("slurs", []).append({"type": "start", "number": _sl_n})
                        _eve_a.setdefault("slurs", []).append({"type": "stop", "number": _sl_n})
                        dirty_paths.add(_r_a[0])
                        auto_recovered_slurs += 1
    except Exception:
        pass
    if auto_recovered_slurs > 0:
        counts["auto_recovered_slurs"] = auto_recovered_slurs

    for wf in sorted(dirty_paths):
        atomic_write_json(wf, docs_by_path[wf])

    # Universal sparse-spanner check: alert if Step 4a detected multiple expression/wedge marks
    # across the score yet total written wedges + words across all saved windows is still <= 2.
    sparse_warning = False
    sparse_msg = ""
    try:
        s4a_ck = _load_s4a(run_dir)
        tot_det_expr = 0
        expr_units: list[str] = []
        for _u in (s4a_ck.get("units") or []):
            _u_expr = sum(int((_m.get("density") or {}).get("det_expr_count") or 0) for _m in (_u.get("measures") or []))
            tot_det_expr += _u_expr
            if _u_expr >= 2:
                expr_units.append(f"{_u.get('unit_key')}(~{_u_expr})")
        tot_wr_wedges = 0
        tot_wr_words = 0
        for _doc in docs_by_path.values():
            for _m in (_doc.get("measures") or []):
                for _dk in ("header_directions", "directions"):
                    for _d in (_m.get(_dk) or []):
                        if isinstance(_d, dict):
                            if _d.get("type") == "wedge" and _d.get("wedge_type") in ("crescendo", "diminuendo"):
                                tot_wr_wedges += 1
                            elif _d.get("type") == "words" and str(_d.get("text") or _d.get("value") or "").strip():
                                tot_wr_words += 1
                for _v in (_m.get("voices") or []):
                    for _e in (_v.get("events") or []):
                        if not isinstance(_e, dict):
                            continue
                        for _dk in ("directions_before", "directions_after"):
                            for _d in (_e.get(_dk) or []):
                                if isinstance(_d, dict):
                                    if _d.get("type") == "wedge" and _d.get("wedge_type") in ("crescendo", "diminuendo"):
                                        tot_wr_wedges += 1
                                    elif _d.get("type") == "words" and str(_d.get("text") or _d.get("value") or "").strip():
                                        tot_wr_words += 1
        if tot_det_expr >= 4 and (tot_wr_wedges + tot_wr_words) <= 2:
            sparse_warning = True
            sparse_msg = (
                f"SPARSE_SPANNER_WARNING: Step 4a detected ~{tot_det_expr} expression/wedge marks across {', '.join(expr_units[:6])}, "
                f"but all windows combined only have {tot_wr_wedges} wedge(s) and {tot_wr_words} word(s). "
                "Re-inspect the ghost plates in spanner_manifest.json and apply missing wedges (< crescendo / > diminuendo), "
                "words (e.g. cresc./poco/m.d./m.g./pizz./arco), and cross-bar slurs/ties before compile!"
            )
    except Exception:
        pass

    # Check per-unit coverage against 2D hairpin_candidates, dynamics_candidates, curve_candidates & words_candidates
    unverified_hp_units: list[str] = []
    unverified_hp_pixel2d_count = 0
    wedge_direction_conflicts: list[str] = []
    unverified_oct_units: list[str] = []
    octave_endpoint_mismatches: list[str] = []
    unverified_dyn_units: list[str] = []
    unverified_curve_units: list[str] = []
    severe_slur_miss = False
    unverified_words_units: list[str] = []
    total_hp_units = 0
    total_oct_units = 0
    total_dyn_units = 0
    total_curve_units = 0
    total_words_units = 0
    try:
        sm_doc = sm_doc_pre
        if sm_doc is None:
            sm_p = _tasks_dir(run_dir) / "spanner_manifest.json"
            if sm_p.is_file():
                sm_doc = json.loads(sm_p.read_text(encoding="utf-8"))
        if sm_doc is not None:
            wr_wedges_by_uk: dict[str, set[str]] = {}
            wr_octs_by_uk: dict[str, int] = {}
            wr_oct_starts_by_uk_st: dict[tuple[str, int], list[tuple[int, int, str]]] = {}
            wr_oct_stops_by_uk_st: dict[tuple[str, int], list[tuple[int, int]]] = {}
            wr_dyns_by_uk: dict[str, set[str]] = {}
            wr_slurs_by_uk: dict[str, int] = {}
            wr_ties_by_uk: dict[str, int] = {}
            wr_words_by_uk: dict[str, int] = {}
            wr_trills_by_uk: dict[str, int] = {}
            for _doc in docs_by_path.values():
                _uk_d = str(_doc.get("unit_key") or "")
                for _m in (_doc.get("measures") or []):
                    _gm_d = int(_m.get("global_m") or 0)
                    for _dk in ("header_directions", "directions"):
                        for _d in (_m.get(_dk) or []):
                            if not isinstance(_d, dict):
                                continue
                            _dt_l = str(_d.get("type") or "").lower()
                            if _dt_l == "wedge" and _d.get("wedge_type") in ("crescendo", "diminuendo"):
                                wr_wedges_by_uk.setdefault(_uk_d, set()).add(str(_d["wedge_type"]))
                            elif _dt_l in ("octave_shift", "octave-shift"):
                                _ost_d = int(_d.get("staff") or 1)
                                _otp_d = str(_d.get("shift_type") or "").strip().lower()
                                if _otp_d in ("down", "up"):
                                    wr_octs_by_uk[_uk_d] = wr_octs_by_uk.get(_uk_d, 0) + 1
                                    wr_oct_starts_by_uk_st.setdefault((_uk_d, _ost_d), []).append((_gm_d, 0, _otp_d))
                                elif _otp_d == "stop":
                                    wr_oct_stops_by_uk_st.setdefault((_uk_d, _ost_d), []).append((_gm_d, 0))
                            elif _dt_l == "dynamics" and str(_d.get("value") or "").strip():
                                wr_dyns_by_uk.setdefault(_uk_d, set()).add(str(_d["value"]).strip().lower())
                            elif _dt_l == "words" and str(_d.get("text") or _d.get("value") or "").strip():
                                wr_words_by_uk[_uk_d] = wr_words_by_uk.get(_uk_d, 0) + 1
                    for _v in (_m.get("voices") or []):
                        _v_def_st = int(_v.get("default_staff") or (2 if int(_v.get("voice") or 1) >= 5 else 1))
                        _n_idx_v = -1
                        for _e in (_v.get("events") or []):
                            if not isinstance(_e, dict):
                                continue
                            if str(_e.get("kind") or "note").lower() == "note" and not _e.get("chord"):
                                _n_idx_v += 1
                            _cur_ni = max(0, _n_idx_v)
                            if any(
                                (isinstance(_sl, dict) and _sl.get("type") == "start") or (isinstance(_sl, str) and _sl.strip().lower() == "start")
                                for _sl in (_e.get("slurs") or [])
                            ):
                                wr_slurs_by_uk[_uk_d] = wr_slurs_by_uk.get(_uk_d, 0) + 1
                            if any(str(_ti).strip().lower() == "start" for _ti in (_e.get("ties") or [])):
                                wr_ties_by_uk[_uk_d] = wr_ties_by_uk.get(_uk_d, 0) + 1
                            if _e.get("trill") or any("trill" in str(_o).lower() for _o in (_e.get("ornaments") or [])):
                                wr_trills_by_uk[_uk_d] = wr_trills_by_uk.get(_uk_d, 0) + 1
                            for _dk in ("directions_before", "directions_after"):
                                for _d in (_e.get(_dk) or []):
                                    if not isinstance(_d, dict):
                                        continue
                                    _dt_l = str(_d.get("type") or "").lower()
                                    if _dt_l == "wedge" and _d.get("wedge_type") in ("crescendo", "diminuendo"):
                                        wr_wedges_by_uk.setdefault(_uk_d, set()).add(str(_d["wedge_type"]))
                                    elif _dt_l in ("octave_shift", "octave-shift"):
                                        _ost_d = int(_d.get("staff") or _v_def_st)
                                        _otp_d = str(_d.get("shift_type") or "").strip().lower()
                                        if _otp_d in ("down", "up"):
                                            wr_octs_by_uk[_uk_d] = wr_octs_by_uk.get(_uk_d, 0) + 1
                                            wr_oct_starts_by_uk_st.setdefault((_uk_d, _ost_d), []).append((_gm_d, _cur_ni, _otp_d))
                                        elif _otp_d == "stop":
                                            wr_oct_stops_by_uk_st.setdefault((_uk_d, _ost_d), []).append((_gm_d, _cur_ni))
                                    elif _dt_l == "dynamics" and str(_d.get("value") or "").strip():
                                        wr_dyns_by_uk.setdefault(_uk_d, set()).add(str(_d["value"]).strip().lower())
                                    elif _dt_l == "words" and str(_d.get("text") or _d.get("value") or "").strip():
                                        wr_words_by_uk[_uk_d] = wr_words_by_uk.get(_uk_d, 0) + 1
            seen_u_hp: set[str] = set()
            for _pl_idx, _pl in enumerate(sm_doc.get("plates") or [], start=1):
                for _u_m in (_pl.get("units") or []):
                    _uk_m = str(_u_m.get("unit_key") or "")
                    if not _uk_m or _uk_m in seen_u_hp:
                        continue
                    seen_u_hp.add(_uk_m)
                    _hps_u = list(_u_m.get("hairpin_candidates") or [])
                    if _hps_u:
                        total_hp_units += 1
                        _wr_ws = wr_wedges_by_uk.get(_uk_m) or set()
                        if not _wr_ws:
                            _syms = "/".join("<" if h.get("type") == "crescendo" else ">" for h in _hps_u[:3])
                            unverified_hp_units.append(f"Plate#{_pl_idx}:{_uk_m}({_syms})")
                            if any(str(h.get("source") or "pixel_2d") == "pixel_2d" for h in _hps_u):
                                unverified_hp_pixel2d_count += 1
                        else:
                            # Flag direct direction inversion against multi-note pixel_2d hairpins
                            _p2d_multi = [
                                h for h in _hps_u
                                if str(h.get("source") or "pixel_2d") == "pixel_2d"
                                and not (int(h.get("start_m") or 0) == int(h.get("stop_m") or 0) and int(h.get("start_idx") or 0) == int(h.get("stop_idx") or 0))
                                and str(h.get("type") or "") in ("crescendo", "diminuendo")
                            ]
                            _p2d_types = {str(h["type"]) for h in _p2d_multi}
                            if len(_p2d_types) == 1:
                                _want_wt = next(iter(_p2d_types))
                                _opp_wt = "diminuendo" if _want_wt == "crescendo" else "crescendo"
                                if _want_wt not in _wr_ws and _opp_wt in _wr_ws:
                                    _wsym = "<" if _want_wt == "crescendo" else ">"
                                    _osym = ">" if _want_wt == "crescendo" else "<"
                                    wedge_direction_conflicts.append(
                                        f"Plate#{_pl_idx}:{_uk_m}(当前写了{_opp_wt}[{_osym}]，但 2D 像素检测为{_want_wt}[{_wsym}])"
                                    )
                    _octs_u = list(_u_m.get("octave_candidates") or [])
                    if _octs_u:
                        total_oct_units += 1
                        _wr_o = wr_octs_by_uk.get(_uk_m, 0)
                        if _wr_o < len(_octs_u):
                            _olbls = "/".join(str(o.get("label") or "8va") for o in _octs_u[:3])
                            unverified_oct_units.append(f"Plate#{_pl_idx}:{_uk_m}({_olbls} {_wr_o}/{len(_octs_u)})")
                        # Endpoint mismatch check: catch rough Step 4a hand-written 8va/8vb spans whose start/stop
                        # note indices deviate by > 2 from the pixel-detected octave_checklist!
                        for _oc_c in _octs_u:
                            _oc_st = int(_oc_c.get("staff") or 1)
                            _oc_tp = str(_oc_c.get("shift_type") or "down").strip().lower()
                            _oc_sm = int(_oc_c.get("start_m") or 0)
                            _oc_si = int(_oc_c.get("start_idx") or 0)
                            _oc_em = int(_oc_c.get("stop_m") or _oc_sm)
                            _oc_ei = int(_oc_c.get("stop_idx") or 0)
                            _wr_sts = wr_oct_starts_by_uk_st.get((_uk_m, _oc_st)) or []
                            _wr_eps = wr_oct_stops_by_uk_st.get((_uk_m, _oc_st)) or []
                            if not _wr_sts and not _wr_eps:
                                continue  # already reported by unverified_oct_units
                            _bad_parts: list[str] = []
                            _same_sm_sts = [si for (gm_s, si, tp_s) in _wr_sts if gm_s == _oc_sm and tp_s == _oc_tp]
                            if _same_sm_sts and not any(abs(si - _oc_si) <= 2 for si in _same_sm_sts):
                                _bad_parts.append(f"M{_oc_sm}起点当前#{_same_sm_sts[0]}(走廊检测#{_oc_si})")
                            _same_em_eps = [ei for (gm_e, ei) in _wr_eps if gm_e == _oc_em]
                            if _same_em_eps and not any(abs(ei - _oc_ei) <= 2 for ei in _same_em_eps):
                                _bad_parts.append(f"M{_oc_em}终点当前#{_same_em_eps[0]}(走廊检测#{_oc_ei})")
                            if _bad_parts:
                                octave_endpoint_mismatches.append(
                                    f"Plate#{_pl_idx}:{_uk_m} {_oc_c.get('id','O?')}:{'、'.join(_bad_parts)}"
                                )
                    _dyns_u = list(_u_m.get("dynamics_candidates") or [])
                    if _dyns_u:
                        total_dyn_units += 1
                        if not wr_dyns_by_uk.get(_uk_m):
                            _dvals = "/".join(str(d.get("value") or "") for d in _dyns_u[:3])
                            unverified_dyn_units.append(f"Plate#{_pl_idx}:{_uk_m}({_dvals})")
                    _crvs_u = list(_u_m.get("curve_candidates") or [])
                    if _crvs_u:
                        total_curve_units += 1
                        _want_slur = any(str(c.get("kind") or "") == "slur" for c in _crvs_u)
                        _hi_slurs = [
                            c for c in _crvs_u
                            if str(c.get("kind") or "") == "slur" and float(c.get("conf") or 0.0) >= 0.55
                        ]
                        _want_tie = any(str(c.get("kind") or "") == "tie" for c in _crvs_u)
                        _wr_sl = wr_slurs_by_uk.get(_uk_m, 0)
                        _miss_k: list[str] = []
                        if _want_slur and _wr_sl == 0:
                            _miss_k.append(f"slur(0/{max(1, len(_hi_slurs))})")
                            if len(_hi_slurs) >= 4:
                                severe_slur_miss = True
                        elif len(_hi_slurs) >= 3 and _wr_sl < max(2, int(round(len(_hi_slurs) * 0.55))):
                            _miss_k.append(f"slur({_wr_sl}/{len(_hi_slurs)})")
                            if (len(_hi_slurs) - _wr_sl) >= 4:
                                severe_slur_miss = True
                        if _want_tie and wr_ties_by_uk.get(_uk_m, 0) == 0:
                            _miss_k.append("tie")
                        if _miss_k:
                            unverified_curve_units.append(f"Plate#{_pl_idx}:{_uk_m}({'/'.join(_miss_k)})")
                    _wrds_u = list(_u_m.get("words_candidates") or [])
                    if _wrds_u:
                        total_words_units += 1
                        _only_tr = all(bool(w.get("is_trill")) for w in _wrds_u)
                        _covered_w = (wr_trills_by_uk.get(_uk_m, 0) > 0) if _only_tr else (wr_words_by_uk.get(_uk_m, 0) > 0)
                        if not _covered_w:
                            _wvals = "/".join(str(w.get("text") or "")[:12] for w in _wrds_u[:2])
                            unverified_words_units.append(f"Plate#{_pl_idx}:{_uk_m}({_wvals})")
    except Exception:
        pass

    out_sa: dict[str, Any] = {
        "ok": True,
        "run_dir": str(run_dir),
        "windows_updated": len(dirty_paths),
        "applied": counts,
        "total_applied": sum(counts.values()),
        "warnings": skipped_warnings[:10],
    }
    if patch_submitted_entries > 0 and sum(counts.values()) == 0:
        out_sa["warnings"] = list(out_sa["warnings"]) + [
            "SPANNER_PATCH_ZERO_APPLIED: 你提交了非空补丁但生效 0 条，请核对字段名（顶层应为 wedges/slurs/ties/dynamics/articulations/words/octave_shifts/accidental_fixes，不要写错键名）"
        ]
        if unverified_hp_units or unverified_oct_units or unverified_dyn_units or wedge_direction_conflicts:
            out_sa["needs_spanner_retry"] = True
    if wedge_direction_conflicts:
        out_sa["wedge_direction_conflicts"] = wedge_direction_conflicts[:8]
        out_sa["needs_spanner_retry"] = True
        out_sa["next_action"] = (
            (out_sa.get("next_action") or "")
            + " 检测到发夹线方向与 2D 像素检测相反："
            + "、".join(wedge_direction_conflicts[:6])
            + "；请看放大图核实开口朝右(< crescendo)还是朝左(> diminuendo)，确认写反时在 wedges 中提交正确 type 覆盖修正！"
        ).strip()

    # Micro-zoom sheet verification gate: if spanner_manifest.json generated high-res micro_zoom_sheets
    # containing unwritten articulation or duplicate-chord/chromatic accidental targets, and the agent skipped
    # submitting BOTH articulations and accidental_fixes, prompt ONE focused review of micro_zoom_sheets[]!
    try:
        sm_mz = sm_doc_pre
        if sm_mz is None:
            _sm_mz_p = _tasks_dir(run_dir) / "spanner_manifest.json"
            if _sm_mz_p.is_file():
                sm_mz = json.loads(_sm_mz_p.read_text(encoding="utf-8"))
        if sm_mz is not None:
            _mz_sheets = list(sm_mz.get("micro_zoom_sheets") or [])
            _mz_cl = list(sm_mz.get("micro_zoom_checklist") or [])
            _mz_art_items = [x for x in _mz_cl if "-> articulations" in str(x)]
            _mz_acc_items = [x for x in _mz_cl if "-> accidental_fixes" in str(x)]
            if _mz_sheets and (
                (len(_mz_art_items) >= 2 and counts["articulations"] == 0)
                or (len(_mz_acc_items) >= 1 and counts["accidental_fixes"] == 0)
            ):
                # Count currently written articulations across all windows so already-populated bars don't false-trigger
                _tot_wr_arts = sum(
                    len(e.get("articulations") or [])
                    for _doc in docs_by_path.values()
                    for _m in (_doc.get("measures") or [])
                    for _v in (_m.get("voices") or [])
                    for e in (_v.get("events") or [])
                    if isinstance(e, dict)
                )
                _miss_mz_parts: list[str] = []
                if len(_mz_art_items) >= 2 and counts["articulations"] == 0 and _tot_wr_arts < len(_mz_art_items):
                    _miss_mz_parts.append(f"演奏法({len(_mz_art_items)}处)")
                if len(_mz_acc_items) >= 1 and counts["accidental_fixes"] == 0:
                    _miss_mz_parts.append(f"同音和弦/半音还原({len(_mz_acc_items)}处)")
                if _miss_mz_parts:
                    _mz_paths = [str(s.get("image_path") or "") for s in _mz_sheets if s.get("image_path")]
                    out_sa["unverified_micro_zoom_sheets"] = _mz_paths
                    out_sa["micro_zoom_check_note"] = (
                        f"检测到高清疑点拼板包含未核对的{'与'.join(_miss_mz_parts)}，但本轮补丁未提交任何对应修正。"
                    )
                    out_sa["needs_spanner_retry"] = True
                    out_sa["next_action"] = (
                        (out_sa.get("next_action") or "")
                        + f" 请打开高清疑点拼板 {', '.join(_mz_paths[:3])}，按格顶标题单点核对 {'、'.join(_miss_mz_parts)}（忽略格内旁景），"
                        "将确认存在的演奏法(articulations)与还原/升号修正(accidental_fixes)补跑 1 次 spanner-apply，随后即可 compile！"
                    ).strip()
    except Exception:
        pass
    if unverified_hp_units:
        out_sa["unverified_hairpin_units"] = unverified_hp_units[:12]
        out_sa["hairpin_check_note"] = (
            f"以下 {len(unverified_hp_units)}/{total_hp_units} 个声部在补扫图上标出了青色(<)/品红(>)发夹线候选但当前 wedges=0："
            + "、".join(unverified_hp_units[:10])
        )
        if (len(unverified_hp_units) >= 2 and len(unverified_hp_units) * 2 >= total_hp_units) or (
            total_hp_units <= 5 and unverified_hp_pixel2d_count >= 1
        ):
            out_sa["needs_spanner_retry"] = True
            out_sa["next_action"] = (
                f"检测到你跳过了 {len(unverified_hp_units)}/{total_hp_units} 个含发夹线候选框的声部（见 unverified_hairpin_units）；"
                "请把尚未查看的补扫图（Plate#）全部看一遍，将确认存在的渐强(<)/渐弱(>)（含 placement: above/below）写入补丁并再运行 1 次 spanner-apply，随后即可 compile！"
            )
    if unverified_oct_units:
        out_sa["unverified_octave_units"] = unverified_oct_units[:12]
        out_sa["octave_check_note"] = (
            f"以下 {len(unverified_oct_units)}/{total_oct_units} 个声部在补扫图上标出了翠绿色八度虚线框(octave_checklist: O#:8va/8vb)但当前漏写 octave_shifts："
            + "、".join(unverified_oct_units[:10])
        )
        out_sa["needs_spanner_retry"] = True
        out_sa["next_action"] = (
            (out_sa.get("next_action") or "")
            + f" 检测到 {len(unverified_oct_units)}/{total_oct_units} 个含翠绿色八度虚线框(O#:8va/8vb)的声部漏写 octave_shifts（见 unverified_octave_units）；"
            "请对照 spanner_manifest.json 顶部 octave_checklist 核对补扫图，将确认印出的 8va(shift_type=down)/8vb(shift_type=up) 写入 octave_shifts 后再运行 1 次 spanner-apply！"
        ).strip()
    if octave_endpoint_mismatches:
        out_sa["octave_endpoint_mismatches"] = octave_endpoint_mismatches[:12]
        out_sa["needs_spanner_retry"] = True
        out_sa["next_action"] = (
            (out_sa.get("next_action") or "")
            + " 检测到第 3 步手写的八度移位端点与走廊像素检测偏差超过 2 个音（"
            + "；".join(octave_endpoint_mismatches[:8])
            + "）；请对照补扫图顶部 RH#/LH# 外侧标尺与 octave_checklist 将精确起止序号提交进 octave_shifts（会自动替换旧端点）并补跑 1 次 spanner-apply！"
        ).strip()
    if unverified_dyn_units:
        out_sa["unverified_dynamics_units"] = unverified_dyn_units[:12]
        out_sa["dynamics_check_note"] = (
            f"以下 {len(unverified_dyn_units)}/{total_dyn_units} 个声部在补扫图上标出了琥珀色力度候选(dynamics_checklist)但当前 dynamics=0："
            + "、".join(unverified_dyn_units[:10])
        )
        if len(unverified_dyn_units) >= 2 and len(unverified_dyn_units) * 2 >= total_dyn_units:
            out_sa["needs_spanner_retry"] = True
            out_sa["next_action"] = (
                (out_sa.get("next_action") or "")
                + f" 检测到 {len(unverified_dyn_units)}/{total_dyn_units} 个含琥珀色力度候选(D#:mp/pp/p)的声部未写入 dynamics（见 unverified_dynamics_units）；"
                "请对照 spanner_manifest.json 顶部 dynamics_checklist 核对补扫图，将确认印出的力度补进 dynamics 后再运行 1 次 spanner-apply！"
            ).strip()
    if unverified_curve_units:
        out_sa["unverified_curve_units"] = unverified_curve_units[:12]
        out_sa["curve_check_note"] = (
            f"以下 {len(unverified_curve_units)}/{total_curve_units} 个声部在补扫图上标出了蓝色连音线/延音线候选(curve_checklist: S#:slur / T#:tie)但当前覆盖不足或漏写："
            + "、".join(unverified_curve_units[:10])
        )
        if (len(unverified_curve_units) >= 2 and len(unverified_curve_units) * 2 >= total_curve_units) or severe_slur_miss:
            out_sa["needs_spanner_retry"] = True
            out_sa["next_action"] = (
                (out_sa.get("next_action") or "")
                + f" 检测到 {len(unverified_curve_units)}/{total_curve_units} 个含蓝色圆滑线/延音线候选(S#:slur / T#:tie)的声部覆盖不足或漏写 slurs/ties（见 unverified_curve_units）；"
                "请对照 spanner_manifest.json 顶部 curve_checklist 逐条核对补扫图，补齐确认印出的全部圆滑线(slurs)与同音延音线(ties)后再运行 1 次 spanner-apply！"
            ).strip()
    if unverified_words_units:
        out_sa["unverified_words_units"] = unverified_words_units[:12]
        out_sa["words_check_note"] = (
            f"以下 {len(unverified_words_units)}/{total_words_units} 个声部在补扫图上标出了紫色文字演奏法/速度候选(words_checklist: X#:text)但当前 words=0："
            + "、".join(unverified_words_units[:10])
        )
        if len(unverified_words_units) >= 2 and len(unverified_words_units) * 2 >= total_words_units:
            out_sa["needs_spanner_retry"] = True
            out_sa["next_action"] = (
                (out_sa.get("next_action") or "")
                + f" 检测到 {len(unverified_words_units)}/{total_words_units} 个含紫色文字演奏法/速度候选(X#:text，如 pizz./arco/mit Dämpfer/rasch/cresc./tr)的声部漏写 words/ornaments（见 unverified_words_units）；"
                "请对照 spanner_manifest.json 顶部 words_checklist 核对补扫图，将确认印出的演奏法/速度词写入 words（颤音 tr 写入 ornaments:trill-mark）后再运行 1 次 spanner-apply！"
            ).strip()
    if sparse_warning:
        out_sa["sparse_spanner_warning"] = True
        out_sa["next_action"] = sparse_msg

    # Anti-checklist-shortcut slur-skip guard: on dense scores (>=6 dense bars with >=12 notes),
    # if the model skipped reading plates[] and submitted <=2 slurs while >=3 dense bars still
    # have 0 slurs on RH or LH, flag ONE focused retry naming those exact measures!
    if counts.get("slurs", 0) <= 2:
        _dense_zero_slur_ms: list[str] = []
        _dense_total_cnt = 0
        for _wp_sl, _wdoc_sl in docs_by_path.items():
            for _mm_sl in (_wdoc_sl.get("measures") or []):
                if not isinstance(_mm_sl, dict) or _mm_sl.get("global_m") is None:
                    continue
                _gm_sl = int(_mm_sl["global_m"])
                _n_tot_sl = 0
                _st_has_slur: dict[int, bool] = {}
                _st_n_cnt: dict[int, int] = {}
                for _vv_sl in (_mm_sl.get("voices") or []):
                    if not isinstance(_vv_sl, dict):
                        continue
                    _vid_sl = int(_vv_sl.get("voice") or 1)
                    _vst_sl = int(_vv_sl.get("default_staff") or (2 if _vid_sl >= 5 else 1))
                    for _ee_sl in (_vv_sl.get("events") or []):
                        if not isinstance(_ee_sl, dict) or _ee_sl.get("kind") != "note" or _ee_sl.get("grace"):
                            continue
                        if not _ee_sl.get("chord"):
                            _n_tot_sl += 1
                            _st_n_cnt[_vst_sl] = _st_n_cnt.get(_vst_sl, 0) + 1
                        if _ee_sl.get("slurs"):
                            _st_has_slur[_vst_sl] = True
                if _n_tot_sl >= 12:
                    _dense_total_cnt += 1
                    for _st_k, _cnt_k in _st_n_cnt.items():
                        if _cnt_k >= 8 and not _st_has_slur.get(_st_k):
                            _dense_zero_slur_ms.append(f"M{_gm_sl}:S{_st_k}")
        _dense_zero_slur_ms = sorted(set(_dense_zero_slur_ms))
        if _dense_total_cnt >= 6 and len(_dense_zero_slur_ms) >= 3:
            out_sa["dense_bars_missing_slurs"] = _dense_zero_slur_ms[:12]
            out_sa["needs_spanner_retry"] = True
            out_sa["next_action"] = (
                (out_sa.get("next_action") or "")
                + f" 检测到本次仅提交了 {counts.get('slurs', 0)} 条连音线，且以下高密音群小节仍为 0 条连音线（{', '.join(_dense_zero_slur_ms[:10])}）；"
                "请勿只抄清单，请逐张打开未读的 R2 `plates[]`，直接对照顶部 `RH#` 与底部 `LH#` 0 起始序号补齐可见圆滑线（slurs）后再跑 1 次 spanner-apply！"
            ).strip()

    # Persist spanner_apply_state.json so compile can enforce the 1 allowed retry when needs_spanner_retry=true,
    # while capping retries at 2 total rounds so weak models can NEVER loop infinitely.
    _sa_state_p = _tasks_dir(run_dir) / "spanner_apply_state.json"
    _prev_sa_cnt = 0
    if _sa_state_p.is_file():
        try:
            _prev_sa_doc = json.loads(_sa_state_p.read_text(encoding="utf-8"))
            _prev_sa_cnt = int(_prev_sa_doc.get("apply_count") or 0)
        except Exception:
            _prev_sa_cnt = 0
    _sa_cnt = _prev_sa_cnt + 1
    out_sa["spanner_apply_count"] = _sa_cnt
    if _sa_cnt >= 2 and out_sa.get("needs_spanner_retry"):
        out_sa["spanner_retry_exhausted"] = True
        out_sa["needs_spanner_retry"] = False
        out_sa["next_action"] = "STOP_SPANNER_RETRY：已达 spanner-apply 上限(2轮)，立刻进入第 5 步 compile！"
    try:
        atomic_write_json(
            _sa_state_p,
            {
                "apply_count": _sa_cnt,
                "needs_spanner_retry": bool(out_sa.get("needs_spanner_retry")),
                "next_action": str(out_sa.get("next_action") or ""),
                "octave_endpoint_mismatches": list(out_sa.get("octave_endpoint_mismatches") or []),
                "unverified_octave_units": list(out_sa.get("unverified_octave_units") or []),
                "unverified_hairpin_units": list(out_sa.get("unverified_hairpin_units") or []),
                "dense_bars_missing_slurs": list(out_sa.get("dense_bars_missing_slurs") or []),
            },
        )
    except Exception:
        pass
    return out_sa


def cmd_zoom(
    run_dir: Path,
    unit_key: str,
    global_m: int,
    *,
    staff: int = 1,
    beat: int | None = None,
    notes_spec: str = "",
    x_frac: tuple[float, float] | None = None,
    ref_kind: str = "",
    corridor: str = "",
) -> dict[str, Any]:
    """Budgeted on-demand Level C (sp ~= 38px) or Level D corridor microscope for
    residual 10% visual doubts. Hard-capped at 2 manual calls per measure to prevent loops."""
    from PIL import Image
    from app.step4_omr.vision_crops import (
        crop_level_c_staff,
        locate_suspect_x_ranges_for_measure,
        render_level_d_corridor_sheets,
    )

    jobs = load_step4_jobs(run_dir)
    if isinstance(jobs, tuple):
        jobs = next((x for x in jobs if isinstance(x, list)), [])
    job = next((j for j in jobs if str(j.unit_key) == str(unit_key)), None)
    if job is None:
        return {"ok": False, "error": f"unit_key not found: {unit_key}"}

    mi = int(global_m) - int(job.global_m_start)
    if mi < 0 or mi >= len(job.measure_boxes):
        return {"ok": False, "error": f"measure M{global_m} outside {unit_key} (M{job.global_m_start}-M{job.global_m_end})"}

    # Hard budget check: max 2 manual zooms per (unit_key, global_m)
    ledger_p = _tasks_dir(run_dir) / "manual_zoom_ledger.json"
    try:
        ledger = json.loads(ledger_p.read_text(encoding="utf-8")) if ledger_p.is_file() else {}
        if not isinstance(ledger, dict):
            ledger = {}
    except Exception:
        ledger = {}
    mkey = f"{unit_key}::M{int(global_m)}"
    used = int(ledger.get(mkey) or 0)
    max_per_bar = 2
    if used >= max_per_bar:
        return {
            "ok": False,
            "budget_exhausted": True,
            "used": used,
            "max_per_measure": max_per_bar,
            "message": f"M{global_m} 手动局部放大次数已达上限({max_per_bar}次)，请直接依据已有图提交保存。",
        }

    # Load Step 4a cache for staff geometry and notehead anchors
    u4a_p = run_dir / "step4_omr" / "step4a" / f"{unit_key}.json"
    u4a = json.loads(u4a_p.read_text(encoding="utf-8")) if u4a_p.is_file() else {}
    staves_matched = u4a.get("staves_matched") or []
    m_ancs: list[dict[str, Any]] = []
    for mm in (u4a.get("measures") or []):
        if int(mm.get("global_m") or 0) == int(global_m):
            m_ancs = list(mm.get("anchors") or [])
            break

    clean_x0 = float(job.clean_bbox_px[0])
    clean_y0 = float(job.clean_bbox_px[1])
    bx0 = max(0.0, float(job.measure_boxes[mi][0]) - clean_x0)
    bx1 = float(job.measure_boxes[mi][1]) - clean_x0

    out_dir = run_dir / "step4_omr" / "workbuddy_macros"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Optional Level D pure corridor mode (top 8va / bottom hairpin)
    corr_mode = str(corridor or "").strip().lower()
    if corr_mode in ("top", "bottom"):
        src_p = Path(job.ghost_path) if (getattr(job, "ghost_path", None) and Path(job.ghost_path).is_file()) else Path(job.clean_path)
        im_src = Image.open(src_p).convert("RGB")
        W_s, H_s = im_src.size
        avg_sp = max(6.0, sum(float(st.sp) for st in job.staves) / max(1, len(job.staves))) if job.staves else 10.0
        if corr_mode == "top":
            sy0 = float(job.staves[0].y0) - clean_y0 if job.staves else 0.0
            cy0 = max(0.0, sy0 - 7.5 * avg_sp)
            cy1 = min(float(H_s), sy0 + 0.5 * avg_sp)
            kind_c = "octave"
        else:
            sy1 = float(job.staves[-1].y1) - clean_y0 if job.staves else float(H_s) * 0.7
            cy0 = max(0.0, sy1 - 0.5 * avg_sp)
            cy1 = min(float(H_s), sy1 + 8.5 * avg_sp)
            kind_c = "hairpin"
        sheets = render_level_d_corridor_sheets(
            [{
                "id": f"D_M{global_m}_{corr_mode}",
                "kind": kind_c,
                "image_path": str(src_p),
                "crop_box": (max(0.0, bx0 - 2.0 * avg_sp), cy0, min(float(W_s), bx1 + 2.0 * avg_sp), cy1),
                "label": f"M{global_m} {unit_key} {'顶部 8va 走廊' if corr_mode == 'top' else '底部发夹线走廊'} (Level D)",
            }],
            out_dir,
        )
        if not sheets:
            return {"ok": False, "error": "failed to render corridor strip"}
        fp = out_dir / f"{unit_key}_m{int(global_m):03d}_manual_d_{corr_mode}_{used + 1}.jpg"
        Path(sheets[0]["path"]).replace(fp)
        ledger[mkey] = used + 1
        atomic_write_json(ledger_p, ledger)
        return {
            "ok": True,
            "mode": f"level_d_{corr_mode}",
            "path": str(fp),
            "width_px": sheets[0]["width_px"],
            "height_px": sheets[0]["height_px"],
            "remaining_budget_for_measure": max_per_bar - (used + 1),
        }

    # Standard Level C (sp ~= 38px) full-staff crop
    src_im = Image.open(job.clean_path).convert("RGB")
    W_s, H_s = src_im.size
    st_map: dict[int, tuple[float, float, float]] = {}
    for idx, st in enumerate(staves_matched, start=1):
        sn = int(st.get("staff") or idx)
        sp_s = max(6.0, float(st.get("sp") or 10.0))
        sy0 = float(st.get("y0_clean") if st.get("y0_clean") is not None else (float(st.get("y0") or 0.0) - clean_y0))
        sy1 = float(st.get("y1_clean") if st.get("y1_clean") is not None else (float(st.get("y1") or (sy0 + 4 * sp_s)) - clean_y0))
        st_map[sn] = (sy0, sy1, sp_s)
    if not st_map:
        for idx, st in enumerate(job.staves, start=1):
            st_map[idx] = (float(st.y0) - clean_y0, float(st.y1) - clean_y0, max(6.0, float(st.sp)))

    st_use = int(staff) if int(staff) in st_map else next(iter(st_map.keys()))
    sy0, sy1, sp_s = st_map[st_use]
    top_lim = 0 if (st_use == 1 or 1 not in st_map) else max(0, int(round(0.5 * (st_map[1][1] + sy0) - 1.2 * sp_s)))
    bot_lim = H_s if (st_use == 2 or 2 not in st_map) else min(H_s, int(round(0.5 * (sy1 + st_map[2][0]) + 1.2 * sp_s)))

    note_rng: tuple[int, int] | None = None
    if str(notes_spec or "").strip():
        m_rg = re.match(r"^\s*(\d+)\s*[-:,]\s*(\d+)\s*$", str(notes_spec).strip())
        if m_rg:
            note_rng = (int(m_rg.group(1)), int(m_rg.group(2)))
        elif str(notes_spec).strip().isdigit():
            k = int(str(notes_spec).strip())
            note_rng = (max(1, k - 1), k + 1)

    # Load saved measure if present for beat alignment
    saved_m = None
    win_dir = run_dir / "step4_omr" / "agent_windows"
    if win_dir.is_dir():
        for wf in sorted(win_dir.glob(f"{unit_key}*.json")):
            try:
                wd = json.loads(wf.read_text(encoding="utf-8"))
                for mm in (wd.get("measures") or []):
                    if int(mm.get("global_m") or 0) == int(global_m):
                        saved_m = mm
                        break
            except Exception:
                continue
            if saved_m is not None:
                break

    specs, _ = locate_suspect_x_ranges_for_measure(
        bx0,
        bx1,
        sp_s,
        m_ancs,
        saved_m,
        focus_staff=st_use,
        target_beat=beat,
        note_range=note_rng,
        x_frac=x_frac,
    )
    if not specs:
        specs = [{
            "x0": max(0.0, bx0 - 2.0 * sp_s),
            "x1": min(float(W_s), bx1 + 2.0 * sp_s),
            "label": f"M{global_m} S{st_use} 整小节 C 档",
        }]
    sp0 = specs[0]
    ref_k = str(ref_kind or "").strip().lower() or None
    hdr = f"M{global_m} {unit_key} {sp0.get('label') or f'S{st_use} C 档'}"
    im_c, eff_sp = crop_level_c_staff(
        src_im,
        float(sp0["x0"]),
        float(sp0["x1"]),
        sy0,
        sy1,
        sp_s,
        corridor_top_limit=top_lim,
        corridor_bot_limit=bot_lim,
        ref_kind=ref_k,
        header_text=hdr,
    )
    fp = out_dir / f"{unit_key}_m{int(global_m):03d}_manual_c_s{st_use}_{used + 1}.jpg"
    im_c.save(fp, format="JPEG", quality=93, subsampling=0, optimize=True)
    ledger[mkey] = used + 1
    atomic_write_json(ledger_p, ledger)
    return {
        "ok": True,
        "mode": "level_c_manual",
        "path": str(fp),
        "width_px": im_c.width,
        "height_px": im_c.height,
        "rendered_sp": eff_sp,
        "ref_card": ref_k,
        "label": hdr,
        "remaining_budget_for_measure": max_per_bar - (used + 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Universal Desktop Agent Step 2-5 OMR CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Legacy quick bootstrap: local Step 2 -> Step 3 -> Step 4a prepare")
    p_init.add_argument("pdf_path", help="Local path to score PDF or image (PNG/JPG)")
    p_init.add_argument("--pages", default="", help="Optional page range filter, e.g. '1-10'")
    p_init.add_argument("--band", action="store_true", help="Enable Band/TAB/Drum-Kit extension")
    p_init.add_argument("--contemporary", action="store_true", help="Enable Contemporary / Extended MusicXML 4.0 notation mode")
    p_init.add_argument("--profile", choices=["standard", "precision", "workbuddy"], default="standard", help="Step 4 window profile")

    p_s2p = sub.add_parser("step2-prepare", help="Step 2a ($0): render numbered pages & local staff anchors for Agent AI roster")
    p_s2p.add_argument("pdf_path", help="Local path to score PDF or image (PNG/JPG)")
    p_s2p.add_argument("--pages", default="", help="Optional page range filter, e.g. '1-10'")
    p_s2p.add_argument("--band", action="store_true", help="Enable Band/TAB/Drum-Kit extension")
    p_s2p.add_argument("--contemporary", action="store_true", help="Enable Contemporary / Extended MusicXML 4.0 notation mode")

    p_s2a = sub.add_parser("step2-apply", help="Step 2b ($0): apply Agent AI vision roster JSON & verify conflicts")
    p_s2a.add_argument("--run-dir", default="", help="Run directory or run_id")
    p_s2a.add_argument("json_input", help="Path to Step 2 patch JSON file (or raw JSON string)")

    p_s3s = sub.add_parser("step3-slice", help="Step 3a ($0): run Step 3 cropping and return triage doubts / barline suspects")
    p_s3s.add_argument("--run-dir", default="", help="Run directory or run_id")

    p_s3f = sub.add_parser("step3-fix", help="Step 3b ($0): apply Agent AI corrections for Step 3 doubts / barlines")
    p_s3f.add_argument("--run-dir", default="", help="Run directory or run_id")
    p_s3f.add_argument("json_input", help="Path to Step 3 fix JSON file (or raw JSON string)")

    p_prep = sub.add_parser("prepare", help="Run Step 4a ($0) and build agent_tasks/manifest.json")
    p_prep.add_argument("--run-dir", default="", help="Run directory or run_id (default: latest Step 3 run)")
    p_prep.add_argument("--pages", default="", help="Optional page range filter, e.g. '1-4'")
    p_prep.add_argument("--force-4a", action="store_true", help="Force recompute Step 4a")
    p_prep.add_argument("--profile", choices=["standard", "precision", "workbuddy"], default="standard", help="Window & prompt profile: 'standard', 'precision', or 'workbuddy' (single-image sp-bounded for WorkBuddy/DeepSeek)")
    p_prep.add_argument("--ignore-barline-suspect", action="store_true", help="Proceed past unresolved Step 3 barline_suspect warning after visual confirmation")

    p_rs = sub.add_parser("review-sheet", help="Stitch residual save_needs_fix windows into <=1480px diagnostic review sheets")
    p_rs.add_argument("--run-dir", default="", help="Run directory or run_id")
    p_rs.add_argument("--max-tiles", type=int, default=4, help="Max flagged windows per review sheet")

    p_sm = sub.add_parser("set-meters", help="Lock cross-staff verified page meter map into all window prompts")
    p_sm.add_argument("--run-dir", default="", help="Run directory or run_id")
    p_sm.add_argument("meter_json", help="JSON file or string mapping measure number to time_sig, e.g. '{\"1\":\"4/4\",\"2\":\"3/4\"}'")

    p_sp = sub.add_parser("spanner-prepare", help="Render <=920px 100%-coverage packed ghost plates & note-index map for expression/spanner sweep")
    p_sp.add_argument("--run-dir", default="", help="Run directory or run_id")
    p_sp.add_argument("--pages", default="", help="Optional page range filter")
    p_sp.add_argument("--mode", choices=["auto", "full", "half"], default="auto", help="Single-staff packing mode: auto (>12/page=full, <=12=half), full, or half")

    p_sa = sub.add_parser("spanner-apply", help="Merge incremental wedges/slurs/ties/8va/pedals/dynamics/trills/articulations without altering notes")
    p_sa.add_argument("--run-dir", default="", help="Run directory or run_id")
    p_sa.add_argument("patch_json", help="Path to spanner overlay JSON file or raw JSON string")

    p_zm = sub.add_parser("zoom", help="Budgeted on-demand Level C (sp~=38px) or Level D corridor microscope (max 2/measure)")
    p_zm.add_argument("--run-dir", default="", help="Run directory or run_id")
    p_zm.add_argument("unit_key", help="Unit key, e.g. p002_s03_u03")
    p_zm.add_argument("measure", type=int, help="Global measure number, e.g. 14")
    p_zm.add_argument("--staff", type=int, default=1, help="Target staff (1=RH, 2=LH)")
    p_zm.add_argument("--beat", type=int, default=None, help="1-based beat number to zoom")
    p_zm.add_argument("--notes", default="", help="1-based note index range, e.g. '4-8'")
    p_zm.add_argument("--x-frac", nargs=2, type=float, default=None, metavar=("LO", "HI"), help="Explicit horizontal fraction in bar, e.g. 0.45 0.75")
    p_zm.add_argument("--ref", choices=["", "rest", "articulation"], default="", help="Optional top standard symbol reference card")
    p_zm.add_argument("--corridor", choices=["", "top", "bottom"], default="", help="Optional Level D pure corridor strip (top=8va, bottom=hairpin)")

    p_diag_zip = sub.add_parser("diagnostic-zip", help="Create local Agent diagnostics. Includes score data and file paths.")
    p_diag_zip.add_argument("--run-dir", required=True)
    p_review_marks = sub.add_parser("marks-review", help="Inspect page markings before export")
    p_review_marks.add_argument("--run-dir", required=True)
    p_review_marks.add_argument("--confirm", type=int, help="Page compared to the original")
    p_review_marks.add_argument("--token", default="")
    p_review_marks.add_argument("--evidence", default="", help="Describe visible text and marks checked")
    p_stat = sub.add_parser("status", help="Show completed vs pending windows by page")
    p_stat.add_argument("--run-dir", default="", help="Run directory or run_id (default: latest Step 3 run)")

    p_stat.add_argument("--brief", action="store_true")
    p_save = sub.add_parser("save", help="Validate and atomically save one window transcription JSON")
    p_save.add_argument("--run-dir", default="", help="Run directory or run_id (default: latest Step 3 run)")
    p_save.add_argument("--agent", default="desktop-agent-high", help="Optional agent/model label")
    p_save.add_argument("unit_key", help="Unit key, e.g. p001_s01_u01")
    p_save.add_argument("window_file", help="Window PNG filename from manifest.json")
    p_save.add_argument("json_input", help="Path to JSON file (or raw JSON string)")

    p_comp = sub.add_parser("compile", help="Merge saved windows, run Step 4c + MusicXML + Step 5 synthesis + web UI sync")
    p_comp.add_argument("--run-dir", default="", help="Run directory or run_id (default: latest Step 3 run)")
    p_comp.add_argument("--pages", default="", help="Optional page range filter")
    p_comp.add_argument("--agent", default="desktop-agent-high", help="Optional agent/model label")
    p_comp.add_argument(
        "--no-normalize-playback-terms",
        action="store_true",
        help="Disable 5-language playback-term normalization into playable MusicXML notations",
    )
    p_comp.add_argument(
        "--allow-unfixed",
        action="store_true",
        help="Allow compile even when a window still has save_needs_fix=true on its 1st save attempt",
    )

    p_prompt = sub.add_parser("prompt", help="Print the ready-to-paste universal desktop Agent handoff prompt")
    p_prompt.add_argument("--run-dir", default="", help="Optional run directory or run_id")
    p_prompt.add_argument("--pages", default="", help="Optional page range filter")
    p_prompt.add_argument("--profile", choices=["standard", "precision", "workbuddy"], default="standard", help="Prompt profile: 'standard', 'precision', or 'workbuddy'")

    args = parser.parse_args()
    if args.cmd == "init":
        res = cmd_init(
            Path(args.pdf_path),
            pages=args.pages,
            enable_band=bool(args.band),
            enable_contemporary=bool(args.contemporary),
            profile=args.profile,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    if args.cmd == "step2-prepare":
        res = cmd_step2_prepare(
            Path(args.pdf_path),
            pages=args.pages,
            enable_band=bool(args.band),
            enable_contemporary=bool(args.contemporary),
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    if args.cmd == "prompt":
        rd = resolve_run_dir(args.run_dir) if args.run_dir else None
        print(build_agent_handoff_prompt(rd, pages=args.pages, profile=args.profile))
        return

    need_s3 = args.cmd not in ("step2-apply", "step3-slice")
    rd = resolve_run_dir(args.run_dir, require_step3=need_s3)
    if args.cmd == "step2-apply":
        res = cmd_step2_apply(rd, args.json_input)
    elif args.cmd == "step3-slice":
        res = cmd_step3_slice(rd)
    elif args.cmd == "step3-fix":
        try:
            res = cmd_step3_fix(rd, args.json_input)
        except (TypeError, ValueError, KeyError) as exc:
            res = dict(ok=False, proceed_to_step4=False, error="INVALID_STEP3_PATCH", message=str(exc),
                       next_action="Check page_no, systems_xs and numeric boundaries against the current layout.")
    elif args.cmd == "prepare":
        res = cmd_prepare(
            rd,
            pages=args.pages or None,
            force_4a=bool(args.force_4a),
            profile=args.profile,
            ignore_barline_suspect=bool(args.ignore_barline_suspect),
        )
    elif args.cmd == "review-sheet":
        res = cmd_review_sheet(rd, max_tiles=int(args.max_tiles))
    elif args.cmd == "set-meters":
        res = cmd_set_meters(rd, args.meter_json)
    elif args.cmd == "spanner-prepare":
        res = cmd_spanner_prepare(rd, pages=args.pages or None, mode=args.mode)
    elif args.cmd == "spanner-apply":
        res = cmd_spanner_apply(rd, args.patch_json)
    elif args.cmd == "zoom":
        res = cmd_zoom(
            rd,
            args.unit_key,
            int(args.measure),
            staff=int(args.staff),
            beat=args.beat,
            notes_spec=args.notes,
            x_frac=(float(args.x_frac[0]), float(args.x_frac[1])) if args.x_frac else None,
            ref_kind=args.ref,
            corridor=args.corridor,
        )
    elif args.cmd == "diagnostic-zip":
        from app.step4_omr.agent_quality import diagnostics
        res = diagnostics(rd, _delivery(rd))
    elif args.cmd == "marks-review":
        res = _delivery(rd, show_review=True, confirm=args.confirm, token=args.token, evidence=args.evidence)
    elif args.cmd == "status":
        res = _delivery(rd) if args.brief else cmd_status(rd)
    elif args.cmd == "save":
        res = cmd_save(rd, args.unit_key, args.window_file, args.json_input, agent_label=args.agent)
    elif args.cmd == "compile":
        res = cmd_compile(
            rd,
            pages=args.pages or None,
            agent_label=args.agent,
            normalize_playback_terms=not bool(args.no_normalize_playback_terms),
            allow_unfixed=bool(args.allow_unfixed),
        )
    else:
        raise SystemExit(f"Unknown command: {args.cmd}")
    print(json.dumps(res, ensure_ascii=False, indent=2))
    if args.cmd in ("compile", "marks-review", "step2-apply", "step3-fix", "save", "prepare") and res.get("ok") is False:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
