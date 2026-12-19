"""Zero-API local bridge for Step 4 OMR using Antigravity's native vision model.

Guarantees 100% code-path parity with the external API pipeline:
  1. `prepare` — runs exact `load_step4_jobs` + `run_step4a` + `_build_window_prompt` to export
     the identical dual images and prompts that the API pipeline sends.
  2. `verify`  — ingests per-window JSON responses, runs exact `stitch_unit_measures` ->
     `step4b_vlm_raw.json` -> `run_step4c(enable_ghost_lookback=False)` -> exports exact
     `_crop_measure_ghost_image` + `_build_ghost_repair_prompt` for any flagged measures.
  3. `compile` — applies any Ghost-repaired measure JSONs through exact `verify_measure`,
     barline/span/repeat sanitization -> `step4c_verified.json` -> exact `compile_preview_musicxml`.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

from app.step4_omr.copista_draft import run_step4a
from app.step4_omr.ghost_reviewer import (
    _build_ghost_repair_prompt,
    _crop_measure_ghost_image,
    run_step4c,
)
from app.step4_omr.loader import load_step4_jobs
from app.step4_omr.pipeline import compile_preview_musicxml
from app.step4_omr.schema import (
    Step4UnitJob,
    atomic_write_json,
    load_json_if_exists,
)
from app.step4_omr.verifier import (
    _doubt_overlapping_measures,
    audit_repeat_and_ending_structure,
    measure_error_score,
    verify_and_balance_track_spans,
    verify_and_sanitize_barlines,
    verify_measure,
)
from app.step4_omr.vlm_reader import (
    _build_window_prompt,
    _initial_entry_state,
    extract_json_object,
    load_skill_prompt,
    stitch_unit_measures,
)


def _page_default_time_sigs(jobs: list[Step4UnitJob]) -> dict[tuple[str, int], str | None]:
    page_default_ts: dict[tuple[str, int], str | None] = {}
    last_known_ts: dict[str, str | None] = {}
    for j in jobs:
        tk = "|".join(j.track_ids) or j.unit_key
        if (tk, j.page_no) not in page_default_ts:
            found = None
            for tsp in j.time_signatures_prior:
                if int(tsp.get("bar_in_system") or 0) == 1 and tsp.get("value"):
                    found = str(tsp["value"])
                    break
            if not found and j.time_signatures_prior:
                found = str(j.time_signatures_prior[0].get("value") or "") or None
            page_default_ts[(tk, j.page_no)] = found or last_known_ts.get(tk)
            if page_default_ts[(tk, j.page_no)]:
                last_known_ts[tk] = page_default_ts[(tk, j.page_no)]
    return page_default_ts


def _iter_unit_windows(job: Step4UnitJob, u4a: dict[str, Any]) -> list[dict[str, Any]]:
    rw_list = list(u4a.get("reading_windows") or [])
    if rw_list:
        return [
            {
                "file": rw["window_file"],
                "resolved_path": rw["zoom_clean_path"],
                "anchored_path": rw["anchored_path"],
                "global_m_start": rw["global_m_start"],
                "global_m_end": rw["global_m_end"],
                "has_clef_key_reminder": rw.get("has_clef_key_reminder", False),
                "clef_key_may_changed": False,
                "measures_in_window": rw.get("measures_in_window") or [],
            }
            for rw in rw_list
        ]
    anch_by_win = {
        str(aw["window_file"]): str(aw["anchored_path"])
        for aw in (u4a.get("anchored_windows") or [])
    }
    return [
        dict(w, anchored_path=anch_by_win.get(str(w.get("file") or ""), ""))
        for w in job.windows
    ]


def cmd_prepare(
    run_dir: Path | str,
    *,
    pages: str | None = None,
    track_id: str | None = None,
    force: bool = False,
    skip_all_rest: bool = False,
    trust_mode: str = "vlm_first",
) -> dict[str, Any]:
    """Run exact 4a and export identical dual-image reading tasks & prompts for Antigravity."""
    rd = Path(run_dir)
    _step2, _step3, jobs = load_step4_jobs(rd, pages=pages, track_id=track_id)
    if not jobs:
        raise RuntimeError(f"No Step 4 units matched in {rd} (pages={pages!r}, track_id={track_id!r})")

    step4a_doc, stats_4a = run_step4a(rd, jobs, force=force, skip_all_rest=skip_all_rest)
    s4a_by_unit = {str(u["unit_key"]): u for u in (step4a_doc.get("units") or []) if u.get("unit_key")}

    bridge_dir = rd / "step4_omr" / "agent_bridge"
    prompts_dir = bridge_dir / "prompts"
    resp_dir = bridge_dir / "responses"
    prompts_dir.mkdir(parents=True, exist_ok=True)
    resp_dir.mkdir(parents=True, exist_ok=True)

    skill_path = bridge_dir / "system_prompt.md"
    skill_path.write_text(load_skill_prompt(), encoding="utf-8")

    page_ts = _page_default_time_sigs(jobs)
    tasks: list[dict[str, Any]] = []
    skipped_units: list[dict[str, Any]] = []

    for job in jobs:
        u4a = s4a_by_unit.get(job.unit_key) or {}
        tk = "|".join(job.track_ids) or job.unit_key
        seed_ts = page_ts.get((tk, job.page_no))
        entry_state = _initial_entry_state(
            job,
            {"time_sig": seed_ts} if seed_ts else None,
            is_new_page=True,
            staves_matched=u4a.get("staves_matched"),
        )
        rec_tier = str(u4a.get("recommended_tier") or "dense").strip().lower()
        if u4a.get("draft_mode") == "skipped_all_rest" or (skip_all_rest and rec_tier == "skip"):
            skipped_units.append({
                "unit_key": job.unit_key,
                "label": job.label_zh or job.canonical_instrument or job.unit_key,
                "time_sig": entry_state.get("time_sig"),
                "reason": u4a.get("draft_mode") or "skip_tier",
            })
            continue

        m_anchors = {
            int(m["global_m"]): list(m.get("anchors") or [])
            for m in (u4a.get("measures") or [])
        }
        m_density = {
            int(m["global_m"]): (m.get("density") or {})
            for m in (u4a.get("measures") or [])
            if m.get("global_m") is not None
        }
        for win_meta in _iter_unit_windows(job, u4a):
            wf = str(win_meta.get("file") or "")
            w_stem = Path(wf).stem or f"{job.unit_key}_w1"
            imgs: list[str] = []
            zp = Path(str(win_meta.get("resolved_path") or ""))
            ap = Path(str(win_meta.get("anchored_path") or ""))
            if zp.exists():
                imgs.append(str(zp))
            if ap.exists():
                imgs.append(str(ap))

            prompt_txt = _build_window_prompt(
                job,
                win_meta,
                m_anchors,
                entry_state,
                dual_image=(len(imgs) >= 2),
                staves_matched=u4a.get("staves_matched"),
                trust_mode=trust_mode,
                m_density=m_density,
            )
            p_file = prompts_dir / f"{w_stem}.txt"
            p_file.write_text(prompt_txt, encoding="utf-8")
            r_file = resp_dir / f"{w_stem}.json"

            tasks.append({
                "unit_key": job.unit_key,
                "page_no": job.page_no,
                "system_idx": job.system_idx,
                "unit_idx": job.unit_idx,
                "instrument": job.canonical_instrument or job.label_zh,
                "label_zh": job.label_zh,
                "staff_type": job.staff_type,
                "is_tab_pair": bool(job.is_tab_pair),
                "band_extension": bool(job.band_extension),
                "contemporary_extension": bool(job.contemporary_extension),
                "window_file": wf,
                "global_m_start": int(win_meta.get("global_m_start") or job.global_m_start),
                "global_m_end": int(win_meta.get("global_m_end") or job.global_m_end),
                "measures_in_window": win_meta.get("measures_in_window") or [],
                "entry_state": entry_state,
                "images": imgs,
                "prompt_path": str(p_file),
                "response_path": str(r_file),
            })

    manifest = {
        "schema_version": "agent_bridge_manifest_v1",
        "run_dir": str(rd),
        "layout_run_id": jobs[0].layout_run_id,
        "pages_filter": pages,
        "track_filter": track_id,
        "trust_mode": trust_mode,
        "system_prompt_path": str(skill_path),
        "step4a_stats": stats_4a,
        "tasks_total": len(tasks),
        "skipped_units": skipped_units,
        "tasks": tasks,
    }
    manifest_path = bridge_dir / "manifest.json"
    atomic_write_json(manifest_path, manifest)
    return {
        "manifest_path": str(manifest_path),
        "system_prompt_path": str(skill_path),
        "tasks_total": len(tasks),
        "skipped_units_total": len(skipped_units),
        "step4a_stats": stats_4a,
    }


def cmd_verify(
    run_dir: Path | str,
    *,
    pages: str | None = None,
    track_id: str | None = None,
    agent_model_label: str = "antigravity-native",
) -> dict[str, Any]:
    """Ingest per-window JSONs -> exact stitch_unit_measures -> exact 4c verification -> export Ghost tasks."""
    rd = Path(run_dir)
    step4_dir = rd / "step4_omr"
    bridge_dir = step4_dir / "agent_bridge"
    manifest = load_json_if_exists(bridge_dir / "manifest.json")
    if not isinstance(manifest, dict):
        raise FileNotFoundError(f"Missing {bridge_dir / 'manifest.json'} — run 'prepare' first")

    eff_pages = pages if pages is not None else manifest.get("pages_filter")
    eff_track = track_id if track_id is not None else manifest.get("track_filter")
    _step2, _step3, jobs = load_step4_jobs(rd, pages=eff_pages, track_id=eff_track)
    job_by_key = {j.unit_key: j for j in jobs}

    step4a_doc = load_json_if_exists(step4_dir / "step4a_copista.json") or {"units": []}
    s4a_anchors_by_unit_m: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for u in step4a_doc.get("units") or []:
        uk = str(u.get("unit_key") or "")
        for m in u.get("measures") or []:
            s4a_anchors_by_unit_m[(uk, int(m["global_m"]))] = list(m.get("anchors") or [])

    tasks_by_unit: dict[str, list[dict[str, Any]]] = {}
    for t in manifest.get("tasks") or []:
        tasks_by_unit.setdefault(str(t["unit_key"]), []).append(t)
    skipped_by_unit = {str(s["unit_key"]): s for s in (manifest.get("skipped_units") or [])}

    window_calls: list[dict[str, Any]] = []
    units_4b: list[dict[str, Any]] = []
    missing_responses: list[str] = []

    for job in jobs:
        if job.unit_key in skipped_by_unit and job.unit_key not in tasks_by_unit:
            sk_info = skipped_by_unit[job.unit_key]
            stitched_ms = [
                {
                    "global_m": job.global_m_start + mi,
                    "bar_in_system": mi + 1,
                    "unmeasured": False,
                    "time_sig": sk_info.get("time_sig"),
                    "right_barline": "regular",
                    "attributes_changes": [],
                    "header_directions": [],
                    "voices": [
                        {
                            "voice": (st.staff_local_idx - 1) * 4 + 1,
                            "default_staff": st.staff_local_idx,
                            "owner": None,
                            "events": [{"kind": "measure_rest", "staff": st.staff_local_idx}],
                        }
                        for st in job.staves
                    ],
                    "vlm_notes": "SKIPPED_ALL_REST",
                }
                for mi in range(len(job.measure_boxes))
            ]
            units_4b.append({
                "unit_key": job.unit_key,
                "page_no": job.page_no,
                "system_idx": job.system_idx,
                "unit_idx": job.unit_idx,
                "track_ids": job.track_ids,
                "n_staves": job.n_staves,
                "is_unpitched": job.is_unpitched,
                "tier": "skip",
                "trust_mode": "balanced",
                "model": "local_skip",
                "measures": stitched_ms,
            })
            continue

        u_tasks = tasks_by_unit.get(job.unit_key) or []
        u_wcs: list[dict[str, Any]] = []
        for t in u_tasks:
            rp = Path(str(t["response_path"]))
            if not rp.exists():
                missing_responses.append(str(rp))
                continue
            raw_txt = rp.read_text(encoding="utf-8")
            parsed = extract_json_object(raw_txt)
            ov_by_gm = {
                int(mw["global_m"]): bool(mw.get("is_overlap_left") or mw.get("is_overlap_right"))
                for mw in (t.get("measures_in_window") or [])
            }
            out_ms: list[dict[str, Any]] = []
            for m_obj in parsed.get("measures") or []:
                if not isinstance(m_obj, dict):
                    continue
                gm = int(m_obj.get("global_m") or 0)
                mc = dict(m_obj)
                mc["_is_overlap"] = ov_by_gm.get(gm, False)
                out_ms.append(mc)
            wc = {
                "unit_key": job.unit_key,
                "window_file": t["window_file"],
                "global_m_start": int(t["global_m_start"]),
                "global_m_end": int(t["global_m_end"]),
                "dual_image": len(t.get("images") or []) >= 2,
                "tier": "dense",
                "enable_thinking": True,
                "entry_state": t.get("entry_state") or {},
                "exit_state": parsed.get("exit_state") if isinstance(parsed.get("exit_state"), dict) else (t.get("entry_state") or {}),
                "measures": out_ms,
                "model": agent_model_label,
                "trust_mode": str(manifest.get("trust_mode") or "vlm_first"),
            }
            u_wcs.append(wc)
            window_calls.append(wc)

        stitched_ms = stitch_unit_measures(job, u_wcs)
        units_4b.append({
            "unit_key": job.unit_key,
            "page_no": job.page_no,
            "system_idx": job.system_idx,
            "unit_idx": job.unit_idx,
            "track_ids": job.track_ids,
            "n_staves": job.n_staves,
            "is_unpitched": job.is_unpitched,
            "tier": "dense",
            "trust_mode": str(manifest.get("trust_mode") or "vlm_first"),
            "model": agent_model_label,
            "measures": stitched_ms,
        })

    if missing_responses:
        raise FileNotFoundError(
            f"Missing {len(missing_responses)} window response file(s), e.g.: {missing_responses[:3]}"
        )

    step4b_doc = {
        "schema_version": "step4b_v2",
        "layout_run_id": jobs[0].layout_run_id if jobs else "",
        "model": agent_model_label,
        "density_routing": False,
        "dual_image": True,
        "window_calls": window_calls,
        "units": units_4b,
    }
    atomic_write_json(step4_dir / "step4b_vlm_raw.json", step4b_doc)

    # Run exact 4c deterministic verification + barline physics + span balance + repeat audit (0 API calls)
    step4c_doc, stats_4c = run_step4c(
        rd,
        jobs,
        step4a_doc,
        step4b_doc,
        enable_ghost_lookback=False,
        max_rounds=0,
        force=True,
    )

    ghost_crops_dir = step4_dir / "ghost_crops"
    ghost_tasks_dir = bridge_dir / "ghost_prompts"
    ghost_resp_dir = bridge_dir / "ghost_responses"
    ghost_tasks_dir.mkdir(parents=True, exist_ok=True)
    ghost_resp_dir.mkdir(parents=True, exist_ok=True)

    ghost_tasks: list[dict[str, Any]] = []
    for u in step4c_doc.get("units") or []:
        ukey = str(u["unit_key"])
        job = job_by_key.get(ukey)
        if not job:
            continue
        doubts_by_m = _doubt_overlapping_measures(job)
        for m in u.get("measures") or []:
            ver = m.get("verification") if isinstance(m.get("verification"), dict) else {}
            if not ver.get("needs_ghost_review"):
                continue
            gm = int(m.get("global_m") or 0)
            bar_in_sys = int(m.get("bar_in_system") or 1)
            m_doubts = doubts_by_m.get(gm) or []
            m_anchors = s4a_anchors_by_unit_m.get((ukey, gm)) or []

            crop_path = ""
            if job.ghost_path.exists():
                cp = _crop_measure_ghost_image(job, bar_in_sys, m_doubts, ghost_crops_dir / f"{ukey}_m{gm:03d}_ghost.png")
                crop_path = str(cp)
            elif job.clean_path.exists():
                crop_path = str(job.clean_path)

            g_prompt = _build_ghost_repair_prompt(job, m, ver, m_anchors)
            gp_file = ghost_tasks_dir / f"{ukey}_m{gm:03d}.txt"
            gp_file.write_text(g_prompt, encoding="utf-8")
            gr_file = ghost_resp_dir / f"{ukey}_m{gm:03d}.json"
            ghost_tasks.append({
                "unit_key": ukey,
                "global_m": gm,
                "bar_in_system": bar_in_sys,
                "instrument": job.canonical_instrument or job.label_zh,
                "hard_errors": int(ver.get("hard_errors") or 0),
                "doubt_triggers": int(ver.get("doubt_triggers") or 0),
                "issue_codes": [str(it.get("code") or "") for it in (ver.get("issues") or [])],
                "ghost_image_path": crop_path,
                "prompt_path": str(gp_file),
                "response_path": str(gr_file),
            })

    ghost_manifest = {
        "schema_version": "agent_bridge_ghost_v1",
        "run_dir": str(rd),
        "tasks_total": len(ghost_tasks),
        "tasks": ghost_tasks,
    }
    ghost_manifest_path = bridge_dir / "ghost_manifest.json"
    atomic_write_json(ghost_manifest_path, ghost_manifest)
    return {
        "step4b_path": str(step4_dir / "step4b_vlm_raw.json"),
        "step4c_path": str(step4_dir / "step4c_verified.json"),
        "ghost_manifest_path": str(ghost_manifest_path),
        "measures_total": stats_4c["measures_total"],
        "before_ghost_exact": stats_4c["before_ghost_exact"],
        "ghost_tasks_total": len(ghost_tasks),
        "ghost_tasks": [
            {"unit_key": t["unit_key"], "global_m": t["global_m"], "issue_codes": t["issue_codes"]}
            for t in ghost_tasks
        ],
    }


def cmd_compile(
    run_dir: Path | str,
    *,
    pages: str | None = None,
    track_id: str | None = None,
    normalize_playback_terms: bool = True,
) -> dict[str, Any]:
    """Apply any Ghost-repaired JSONs through exact 4c verification and run exact `compile_preview_musicxml`."""
    rd = Path(run_dir)
    step4_dir = rd / "step4_omr"
    bridge_dir = step4_dir / "agent_bridge"
    manifest = load_json_if_exists(bridge_dir / "manifest.json") or {}
    eff_pages = pages if pages is not None else manifest.get("pages_filter")
    eff_track = track_id if track_id is not None else manifest.get("track_filter")
    trust_mode = str(manifest.get("trust_mode") or "vlm_first")

    step2, _step3, jobs = load_step4_jobs(rd, pages=eff_pages, track_id=eff_track)
    job_by_key = {j.unit_key: j for j in jobs}

    step4a_doc = load_json_if_exists(step4_dir / "step4a_copista.json") or {"units": []}
    step4c_doc = load_json_if_exists(step4_dir / "step4c_verified.json")
    if not isinstance(step4c_doc, dict):
        raise FileNotFoundError(f"Missing {step4_dir / 'step4c_verified.json'} — run 'verify' first")

    ghost_manifest = load_json_if_exists(bridge_dir / "ghost_manifest.json") or {}
    repaired_count = 0
    for gt in ghost_manifest.get("tasks") or []:
        rp = Path(str(gt.get("response_path") or ""))
        if not rp.exists():
            continue
        ukey = str(gt["unit_key"])
        gm = int(gt["global_m"])
        job = job_by_key.get(ukey)
        if not job:
            continue

        parsed = extract_json_object(rp.read_text(encoding="utf-8"))
        cand_m = parsed.get("measure") if isinstance(parsed.get("measure"), dict) else None
        if cand_m is None and isinstance(parsed.get("voices"), list):
            cand_m = parsed
        if not isinstance(cand_m, dict):
            continue

        for u in step4c_doc.get("units") or []:
            if str(u.get("unit_key") or "") != ukey:
                continue
            ms = u.get("measures") or []
            for mi, cur_m in enumerate(ms):
                if int(cur_m.get("global_m") or 0) != gm:
                    continue
                cur_ver = cur_m.get("verification") if isinstance(cur_m.get("verification"), dict) else {}
                cand_c = copy.deepcopy(cand_m)
                cand_c["global_m"] = gm
                cand_c["bar_in_system"] = int(cur_m.get("bar_in_system") or 1)
                cand_ts = str(cand_c.get("time_sig") or cur_m.get("time_sig") or cur_ver.get("time_sig_checked") or "").strip() or None
                if cand_ts:
                    cand_c["time_sig"] = cand_ts

                cand_ver = verify_measure(
                    cand_c,
                    active_ts_str=cand_ts,
                    n_staves=job.n_staves,
                    is_unpitched=job.is_unpitched,
                    barline_trust=job.barline_trust,
                    unit_trust=job.unit_trust,
                    pending_doubts=[],
                    is_first_measure_of_piece=(gm == 1),
                    is_drum_kit=(str(job.staff_type or "").strip().lower() == "drum-kit"),
                    is_tab_pair=bool(getattr(job, "is_tab_pair", False)),
                    tab_lines=int(getattr(job, "tab_lines", 0) or 0),
                    part_name=str(job.canonical_instrument or job.label_zh or ""),
                )
                old_score = measure_error_score(cur_ver)
                new_score = measure_error_score(cand_ver)
                doubt_resolved = (int(cur_ver.get("hard_errors") or 0) == 0 and int(cur_ver.get("doubt_triggers") or 0) > 0 and cand_ver["hard_errors"] == 0)
                if new_score < old_score or doubt_resolved:
                    old_slur_cnt = sum(len(e.get("slurs") or []) for v in (cur_m.get("voices") or []) for e in (v.get("events") or []))
                    new_slur_cnt = sum(len(e.get("slurs") or []) for v in (cand_c.get("voices") or []) for e in (v.get("events") or []))
                    if old_slur_cnt >= 2 and new_slur_cnt == 0:
                        for vo_old, vo_new in zip(cur_m.get("voices") or [], cand_c.get("voices") or []):
                            e_old = vo_old.get("events") or []
                            e_new = vo_new.get("events") or []
                            if len(e_old) == len(e_new):
                                for eo, en in zip(e_old, e_new):
                                    if eo.get("slurs") and not en.get("slurs"):
                                        en["slurs"] = eo["slurs"]
                    cand_ver["ghost_checked"] = True
                    cand_ver["ghost_lookback_rounds"] = 1
                    cand_ver["repair_notes"] = [f"R1: {str(parsed.get('repair_summary') or 'Antigravity Ghost repair')}"]
                    cand_ver["status"] = "repaired" if cand_ver["hard_errors"] == 0 else "warning"
                    cand_c["verification"] = cand_ver
                    ms[mi] = cand_c
                    repaired_count += 1
                break

    # Re-run exact barline physics + span balance + repeat audit whenever repairs landed
    verified_units = step4c_doc.get("units") or []
    if repaired_count > 0:
        step4c_doc["barline_adjustments"] = verify_and_sanitize_barlines(jobs, verified_units)
        all_span_warnings: list[dict[str, Any]] = []
        by_tp: dict[tuple[str, int], list[dict[str, Any]]] = {}
        for u in verified_units:
            tk = "|".join(u.get("track_ids") or []) or u["unit_key"]
            by_tp.setdefault((tk, int(u.get("page_no") or 0)), []).extend(u.get("measures") or [])
        for (tk, pno), ms in by_tp.items():
            for w in verify_and_balance_track_spans(ms):
                all_span_warnings.append({"track": tk, "page_no": pno, **w})
        step4c_doc["span_warnings"] = all_span_warnings
        rep_warns: list[dict[str, Any]] = []
        by_tf: dict[str, list[dict[str, Any]]] = {}
        for u in verified_units:
            tk = "|".join(u.get("track_ids") or []) or u["unit_key"]
            by_tf.setdefault(tk, []).extend(u.get("measures") or [])
        for tk, ms in by_tf.items():
            for rw in audit_repeat_and_ending_structure(sorted(ms, key=lambda m: int(m.get("global_m") or 0))):
                rep_warns.append({"track": tk, **rw})
        step4c_doc["repeat_audit_warnings"] = rep_warns
        atomic_write_json(step4_dir / "step4c_verified.json", step4c_doc)

    outputs = compile_preview_musicxml(
        step2,
        jobs,
        step4c_doc,
        step4_dir,
        step4a_doc=step4a_doc,
        trust_mode=trust_mode,
        normalize_playback_terms=normalize_playback_terms,
    )
    return {
        "ghost_repaired": repaired_count,
        "outputs": [
            {
                "track_key": o["track_key"],
                "part_name": o["part_name"],
                "xml_path": o["xml_path"],
                "status": (o.get("report") or {}).get("status"),
                "dtd_order_violations": (o.get("report") or {}).get("dtd_order_violations"),
                "measures_beat_exact": (o.get("report") or {}).get("measures_beat_exact"),
                "measures_total": (o.get("report") or {}).get("measures_total"),
            }
            for o in outputs
        ],
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Zero-API Antigravity bridge for Step 4 OMR (100% API pipeline parity)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare", help="Run 4a and export identical dual-image window prompts")
    p_prep.add_argument("--run-dir", required=True)
    p_prep.add_argument("--pages", default=None)
    p_prep.add_argument("--track-id", default=None)
    p_prep.add_argument("--force", action="store_true")
    p_prep.add_argument("--skip-all-rest", action="store_true")
    p_prep.add_argument("--trust-mode", default="vlm_first")

    p_ver = sub.add_parser("verify", help="Stitch responses -> 4c verify -> export Ghost repair tasks")
    p_ver.add_argument("--run-dir", required=True)
    p_ver.add_argument("--pages", default=None)
    p_ver.add_argument("--track-id", default=None)

    p_comp = sub.add_parser("compile", help="Apply Ghost repairs -> re-verify -> compile MusicXML 4.0")
    p_comp.add_argument("--run-dir", required=True)
    p_comp.add_argument("--pages", default=None)
    p_comp.add_argument("--track-id", default=None)
    p_comp.add_argument("--no-normalize-playback", action="store_true")

    args = ap.parse_args(argv)
    if args.cmd == "prepare":
        res = cmd_prepare(
            args.run_dir,
            pages=args.pages,
            track_id=args.track_id,
            force=args.force,
            skip_all_rest=args.skip_all_rest,
            trust_mode=args.trust_mode,
        )
    elif args.cmd == "verify":
        res = cmd_verify(args.run_dir, pages=args.pages, track_id=args.track_id)
    else:
        res = cmd_compile(
            args.run_dir,
            pages=args.pages,
            track_id=args.track_id,
            normalize_playback_terms=not args.no_normalize_playback,
        )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
