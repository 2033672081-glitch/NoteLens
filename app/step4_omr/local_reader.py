"""Step 4b Local Reader: Pure-local Copista-28m anchors -> Step 4 IR (0 API calls).

Converts Step 4a local Copista-28m anchors (both 5-line pitched & 1-line unpitched percussion),
detected clef events, and detected key/time signatures directly into `step4b_raw.json` so the
entire Step 4c deterministic verifier + Step 5 full-score alignment & export pipeline runs at $0.
"""
from __future__ import annotations

import time
from collections import Counter
from pathlib import Path
from typing import Any

from app.step4_omr.schema import (
    Step4UnitJob,
    atomic_write_json,
    parse_time_sig,
)


def _resolve_unit_time_sigs(job: Step4UnitJob, u4a: dict[str, Any]) -> dict[int, str]:
    """Return bar_in_system (1-based) -> time_sig from Step 2 prior or Copista-detected bar heads."""
    out: dict[int, str] = {}
    for tsp in job.time_signatures_prior or []:
        if isinstance(tsp, dict) and tsp.get("value"):
            if parse_time_sig(str(tsp["value"])) is not None:
                bi = max(1, int(tsp.get("bar_in_system") or 1))
                out[bi] = str(tsp["value"]).strip()
        elif isinstance(tsp, str) and parse_time_sig(tsp) is not None:
            out.setdefault(1, tsp.strip())

    # Supplement from Copista-detected bar-head time signatures if Step 2 ran local_only
    for sm in u4a.get("staves_matched") or []:
        for dt in sm.get("detected_time_sigs") or []:
            val = str(dt.get("value") or "").strip()
            gm = int(dt.get("global_m") or 0)
            if val and parse_time_sig(val) is not None and gm >= job.global_m_start:
                bi = gm - job.global_m_start + 1
                out.setdefault(bi, val)
    return out


def _convert_unit_anchors_to_measures(
    job: Step4UnitJob,
    u4a: dict[str, Any],
    *,
    carry_ts: str | None = None,
) -> tuple[list[dict[str, Any]], str | None]:
    """Convert one unit's Step 4a Copista anchors into full Step 4 IR measures."""
    n_staves = max(1, int(job.n_staves or 1))
    is_unpitched = bool(job.is_unpitched)
    ts_by_bi = _resolve_unit_time_sigs(job, u4a)
    cur_ts = ts_by_bi.get(1) or carry_ts or "4/4"

    # Collect Copista-detected mid-bar & bar-start clef events per global_m
    clef_evs_by_gm: dict[int, list[dict[str, Any]]] = {}
    for sm in u4a.get("staves_matched") or []:
        for ce in sm.get("clef_events") or []:
            gm_c = int(ce.get("global_m") or 0)
            if gm_c > 0:
                clef_evs_by_gm.setdefault(gm_c, []).append(ce)

    measures_out: list[dict[str, Any]] = []
    # Track pending tie start across consecutive bars per (voice, pitch)
    pending_tie: dict[tuple[int, str], bool] = {}

    m4a_list = list(u4a.get("measures") or [])
    exp_mc = len(job.measure_boxes) if getattr(job, "measure_boxes", None) else max(0, int(job.global_m_end) - int(job.global_m_start) + 1)
    for mi in range(max(len(m4a_list), exp_mc)):
        m4a = m4a_list[mi] if mi < len(m4a_list) else {}
        gm = int(m4a.get("global_m") or (job.global_m_start + mi))
        bi = mi + 1
        if bi in ts_by_bi:
            cur_ts = ts_by_bi[bi]

        ancs = list(m4a.get("anchors") or [])
        voices_out: list[dict[str, Any]] = []

        if not ancs:
            # Emit full-measure rest on every staff of this unit
            for st_i in range(1, n_staves + 1):
                vid = 1 if st_i == 1 else (st_i - 1) * 4 + 1
                voices_out.append({
                    "voice": vid,
                    "default_staff": st_i,
                    "owner": None,
                    "events": [{"kind": "measure_rest", "staff": st_i}],
                })
        else:
            # Group anchors by voice_id while preserving staff ownership
            by_voice: dict[int, list[dict[str, Any]]] = {}
            staff_votes: dict[int, Counter[int]] = {}
            for a in ancs:
                st_no = max(1, min(n_staves, int(a.get("staff") or 1)))
                vid = int(a.get("voice") or (1 if st_no == 1 else (st_no - 1) * 4 + 1))
                staff_votes.setdefault(vid, Counter())[st_no] += 1
                by_voice.setdefault(vid, []).append(a)

            # Ensure every staff in a multi-staff unit has at least one voice (pad silent staff with measure_rest)
            covered_staves = {staff_votes[v].most_common(1)[0][0] for v in by_voice}
            for st_i in range(1, n_staves + 1):
                if st_i not in covered_staves:
                    vid_pad = 1 if st_i == 1 else (st_i - 1) * 4 + 1
                    while vid_pad in by_voice:
                        vid_pad += 1
                    voices_out.append({
                        "voice": vid_pad,
                        "default_staff": st_i,
                        "owner": None,
                        "events": [{"kind": "measure_rest", "staff": st_i}],
                    })

            for vid in sorted(by_voice):
                v_ancs = by_voice[vid]
                def_st = staff_votes[vid].most_common(1)[0][0]
                evs: list[dict[str, Any]] = []

                # Sanitize isolated single-note tuplets that Copista sometimes mis-tags
                tup_counts = Counter(
                    (int(a["tuplet_draft"]["actual"]), int(a["tuplet_draft"]["normal"]))
                    for a in v_ancs
                    if isinstance(a.get("tuplet_draft"), dict) and not a.get("chord")
                )

                for a in v_ancs:
                    kind = str(a.get("kind") or "note").lower()
                    st_no = max(1, min(n_staves, int(a.get("staff") or def_st)))
                    ev: dict[str, Any] = {
                        "anchor_ref": a.get("anchor_id"),
                        "kind": kind if kind in ("note", "rest") else "note",
                        "type": str(a.get("type_draft") or "quarter"),
                        "dots": int(a.get("dots") or 0),
                        "staff": st_no,
                    }
                    if ev["kind"] == "note":
                        if is_unpitched:
                            ev["unpitched"] = True
                            ev["display_step"] = str(a.get("display_step") or "E")
                            ev["display_octave"] = int(a.get("display_octave") or 4)
                        else:
                            pitch_s = str(a.get("pitch_draft") or "C4")
                            ev["pitch"] = pitch_s
                            if a.get("accidental_draft"):
                                ev["accidental"] = str(a["accidental_draft"])

                            # Pair incoming & outgoing ties cleanly
                            has_start = bool(a.get("ties_draft"))
                            has_stop = bool(pending_tie.pop((vid, pitch_s.upper()), False))
                            if has_stop and has_start:
                                ev["tie"] = "continue"
                                pending_tie[(vid, pitch_s.upper())] = True
                            elif has_stop:
                                ev["tie"] = "stop"
                            elif has_start:
                                ev["tie"] = "start"
                                pending_tie[(vid, pitch_s.upper())] = True

                        if a.get("chord") and evs and evs[-1].get("kind") == "note":
                            ev["chord"] = True
                        if a.get("grace"):
                            ev["grace"] = True
                        if a.get("stem") in ("up", "down"):
                            ev["stem"] = a["stem"]

                    td = a.get("tuplet_draft")
                    if isinstance(td, dict) and td.get("actual") and td.get("normal"):
                        tkey = (int(td["actual"]), int(td["normal"]))
                        if tup_counts[tkey] >= 2:
                            ev["tuplet"] = {"actual": tkey[0], "normal": tkey[1]}

                    evs.append(ev)

                voices_out.append({
                    "voice": vid,
                    "default_staff": def_st,
                    "owner": None,
                    "events": evs,
                })

            voices_out.sort(key=lambda v: int(v.get("voice") or 1))

        # Inject mid-bar clef changes detected by Copista
        attr_changes: list[dict[str, Any]] = []
        if not is_unpitched and gm in clef_evs_by_gm:
            for ce in clef_evs_by_gm[gm]:
                if not ce.get("is_bar_start") and ce.get("before_anchor_id") is not None and ce.get("clef"):
                    attr_changes.append({
                        "before_anchor_ref": ce["before_anchor_id"],
                        "staff": int(ce.get("staff") or 1),
                        "clef": str(ce["clef"]),
                    })

        measures_out.append({
            "global_m": gm,
            "bar_in_system": bi,
            "unmeasured": False,
            "time_sig": cur_ts,
            "right_barline": "regular",
            "attributes_changes": attr_changes,
            "header_directions": [],
            "voices": voices_out,
            "vlm_notes": "LOCAL_COPISTA_28M",
        })

    return measures_out, cur_ts


def run_step4b_local(
    run_dir: Path | str,
    jobs: list[Step4UnitJob],
    step4a_doc: dict[str, Any],
    *,
    progress_cb: Any = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Pure-local Step 4b: convert every unit in `step4a_doc` to Step 4 IR with 0 API calls."""
    t0 = time.perf_counter()
    rd = Path(run_dir)
    step4_dir = rd / "step4_omr"
    step4_dir.mkdir(parents=True, exist_ok=True)

    s4a_by_unit = {u["unit_key"]: u for u in (step4a_doc.get("units") or [])}
    units_out: list[dict[str, Any]] = []

    # Carry forward consensus time_sig across systems (when Step 2 ran local_only without time_sig priors)
    sys_ts_carry: str | None = None
    for idx, j in enumerate(jobs, start=1):
        u4a = s4a_by_unit.get(j.unit_key) or {}
        if u4a.get("tier") == "skip" and not any((m.get("anchors") or []) for m in (u4a.get("measures") or [])):
            # Pure all-rest unit
            ms_out, sys_ts_carry = _convert_unit_anchors_to_measures(j, {"measures": []}, carry_ts=sys_ts_carry)
            tier_lbl = "skip"
        else:
            ms_out, sys_ts_carry = _convert_unit_anchors_to_measures(j, u4a, carry_ts=sys_ts_carry)
            tier_lbl = "local"

        units_out.append({
            "unit_key": j.unit_key,
            "page_no": j.page_no,
            "system_idx": j.system_idx,
            "unit_idx": j.unit_idx,
            "track_ids": list(j.track_ids),
            "players": list(j.players),
            "n_staves": j.n_staves,
            "is_unpitched": j.is_unpitched,
            "staff_type": j.staff_type,
            "tier": tier_lbl,
            "model_used": "local-copista-28m",
            "measures": ms_out,
        })
        if callable(progress_cb):
            try:
                progress_cb(idx, len(jobs), f"{j.unit_key} (local)")
            except Exception:
                pass

    elapsed = round(time.perf_counter() - t0, 2)
    doc = {
        "schema_version": "step4b_raw_v1",
        "model": "local-copista-28m",
        "preset": "local",
        "units": units_out,
    }
    atomic_write_json(step4_dir / "step4b_raw.json", doc)

    skip_cnt = sum(1 for u in units_out if u["tier"] == "skip")
    local_cnt = len(units_out) - skip_cnt
    stats = {
        "model": "local-copista-28m",
        "density_routing": False,
        "relaxed_density_tier": False,
        "batch_simple_strips": False,
        "trust_mode": "balanced",
        "dual_image": False,
        "windows_total": len(units_out),
        "skip_units": skip_cnt,
        "api_calls": 0,
        "low_batch_calls": 0,
        "low_batch_units_ok": 0,
        "low_batch_fallbacks": 0,
        "windows_reused": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "total_tokens": 0,
        "by_tier": {
            "skip": {"units": skip_cnt, "api_calls": 0, "windows_reused": 0, "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0, "total_tokens": 0, "models": []},
            "local": {"units": local_cnt, "api_calls": 0, "windows_reused": 0, "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0, "total_tokens": 0, "models": ["local-copista-28m"]},
            "simple": {"units": 0, "api_calls": 0, "windows_reused": 0, "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0, "total_tokens": 0, "models": []},
            "dense": {"units": 0, "api_calls": 0, "windows_reused": 0, "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0, "total_tokens": 0, "models": []},
        },
        "elapsed_sec": elapsed,
    }
    return doc, stats
