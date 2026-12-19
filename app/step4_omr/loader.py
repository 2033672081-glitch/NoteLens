"""Read-only loader that joins step2_roster.json and step3_page_layout.json into Step4UnitJob items."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.step4_omr.schema import (
    StaffPrior,
    Step4UnitJob,
    classify_barline_trust,
    classify_unit_trust,
)


def parse_page_filter(pages_spec: str | None) -> set[int] | None:
    """Parse '1-2,4' -> {1, 2, 4}. Return None if empty/None."""
    if not pages_spec or not str(pages_spec).strip():
        return None
    out: set[int] = set()
    for part in str(pages_spec).split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            a, b = tok.split("-", 1)
            lo, hi = int(a.strip()), int(b.strip())
            if lo > hi:
                lo, hi = hi, lo
            out.update(range(lo, hi + 1))
        else:
            out.add(int(tok))
    return out or None


def _resolve_existing_path(run_dir: Path, raw_path: str | None, fallback_rel: str) -> Path:
    if raw_path:
        p = Path(raw_path)
        if p.exists():
            return p
    return run_dir / fallback_rel


def load_step4_jobs(
    run_dir: Path | str,
    *,
    pages: str | set[int] | None = None,
    track_id: str | None = None,
    unit_keys: set[str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], list[Step4UnitJob]]:
    """Load Step 2 + Step 3 JSONs read-only and assemble ordered Step4UnitJob list."""
    rd = Path(run_dir)
    step2_path = rd / "step2_roster.json"
    step3_path = rd / "step3_page_layout.json"
    if not step2_path.exists():
        raise FileNotFoundError(f"Missing step2_roster.json: {step2_path}")
    if not step3_path.exists():
        raise FileNotFoundError(f"Missing step3_page_layout.json: {step3_path}")

    step2 = json.loads(step2_path.read_text(encoding="utf-8"))
    step3 = json.loads(step3_path.read_text(encoding="utf-8"))

    page_set = parse_page_filter(pages) if isinstance(pages, str) else pages
    step3_pages = list(step3.get("pages") or [])
    if page_set:
        avail_pnos = [int(p.get("page_no") or 0) for p in step3_pages if int(p.get("page_no") or 0) > 0]
        if avail_pnos and not (page_set & set(avail_pnos)):
            # For subset-page runs (e.g. PDF page 5 only, or pages 4-8), users often enter
            # 1-based slice ordinals like "1" or "1-2". Map ordinals cleanly to actual page_no.
            mapped = {avail_pnos[idx - 1] for idx in page_set if 1 <= idx <= len(avail_pnos)}
            if mapped:
                page_set = mapped
    layout_run_id = str(step3.get("layout_run_id") or "")
    source_rev = int(step3.get("source_roster_revision") or step2.get("revision") or 0)
    metadata = dict(step2.get("metadata") or {})

    # Index step2 tracks by track_id
    tracks_by_id: dict[str, dict[str, Any]] = {
        str(t.get("track_id")): t for t in (step2.get("tracks") or []) if t.get("track_id")
    }
    # Index step2 pages -> resolved_staves by staff_id & systems by system_idx
    s2_pages: dict[int, dict[str, Any]] = {
        int(p.get("page_no")): p for p in (step2.get("pages") or []) if p.get("page_no") is not None
    }

    jobs: list[Step4UnitJob] = []
    for p3 in step3.get("pages") or []:
        pno = int(p3.get("page_no") or 0)
        if page_set is not None and pno not in page_set:
            continue

        p2 = s2_pages.get(pno) or {}
        rs_by_id: dict[int, dict[str, Any]] = {
            int(rs.get("staff_id")): rs
            for rs in (p2.get("resolved_staves") or [])
            if rs.get("staff_id") is not None
        }
        s2_sys_by_idx: dict[int, dict[str, Any]] = {
            int(sy.get("system_idx")): sy
            for sy in (p2.get("systems") or [])
            if sy.get("system_idx") is not None
        }
        s3_sys_by_idx: dict[int, dict[str, Any]] = {
            int(sy.get("system_idx")): sy
            for sy in (p3.get("systems") or [])
            if sy.get("system_idx") is not None
        }

        units_sorted = sorted(
            p3.get("units") or [],
            key=lambda u: (int(u.get("system_idx") or 0), int(u.get("unit_idx") or 0)),
        )
        for u in units_sorted:
            sidx = int(u.get("system_idx") or 0)
            uidx = int(u.get("unit_idx") or 0)
            ukey = f"p{pno:03d}_s{sidx:02d}_u{uidx:02d}"
            tids = [str(t) for t in (u.get("track_ids") or [])]

            if track_id and track_id not in tids:
                continue
            if unit_keys and ukey not in unit_keys:
                continue

            s3_sys = s3_sys_by_idx.get(sidx) or {}
            s2_sys = s2_sys_by_idx.get(sidx) or {}

            # Join per-staff priors from step2.resolved_staves
            staff_ids = [int(sid) for sid in (u.get("staff_ids") or [])]
            staves: list[StaffPrior] = []
            for local_i, sid in enumerate(staff_ids, start=1):
                rs = rs_by_id.get(sid) or {}
                staves.append(
                    StaffPrior(
                        staff_local_idx=local_i,
                        staff_id=sid,
                        y0=float(rs.get("y0") if rs.get("y0") is not None else u.get("y0") or 0.0),
                        y1=float(rs.get("y1") if rs.get("y1") is not None else u.get("y1") or 0.0),
                        x0=float(rs.get("x0") or 0.0),
                        x1=float(rs.get("x1") or 0.0),
                        sp=float(rs.get("sp") or u.get("sp") or 10.0),
                        staff_type=str(rs.get("staff_type") or u.get("staff_type") or "5-line"),
                        staff_lines=int(rs.get("staff_lines") or (1 if str(rs.get("staff_type") or "") == "1-line" else (u.get("tab_lines") or 6 if str(rs.get("staff_type") or "") == "tab" else 5))),
                        clef=str(rs.get("clef") or ("TAB" if str(rs.get("staff_type") or "") == "tab" else ("perc" if u.get("is_unpitched") else ("F4" if local_i == 2 and u.get("is_grand") else "G2")))),
                        key_fifths=int(rs.get("key_fifths") or 0),
                        transposition_key=str(rs.get("transposition_key") or "C"),
                        divisi_note=str(rs.get("divisi_note") or ""),
                        all_rest=bool(rs.get("all_rest", False)),
                    )
                )
            staves.sort(key=lambda st: st.y0)
            for idx_fix, st in enumerate(staves, start=1):
                st.staff_local_idx = idx_fix

            primary_track = tracks_by_id.get(tids[0]) if tids else None
            trans_segs = list((primary_track or {}).get("transposition_segments") or [])
            # Heal stale unpitched=True left over from Step 2 manual rename on 5-line pitched strings
            _raw_unp = bool(u.get("is_unpitched", False))
            _u_stype = str(u.get("staff_type") or "5-line").strip().lower()
            _u_fam = str((primary_track or {}).get("family") or "").strip().lower()
            _u_inst_l = str(u.get("canonical_instrument") or "").strip().lower()
            _u_clefs = {str(st.clef or "").strip().upper() for st in staves}
            if _raw_unp and _u_stype == "5-line" and "PERC" not in _u_clefs and (
                _u_fam == "strings"
                or any(k in _u_inst_l for k in ("violin", "viola", "cello", "contrabass", "double bass", "contrebasse"))
            ):
                _raw_unp = False
                trans_segs = [
                    {**s, "unpitched": False, "writes_key_sig": True, "key": ("C" if str(s.get("key") or "").lower() == "unpitched" else s.get("key", "C"))}
                    if isinstance(s, dict) and s.get("unpitched")
                    else s
                    for s in trans_segs
                ]

            clean_file = str(u.get("clean_file") or "")
            ghost_file = str(u.get("ghost_file") or "")
            clean_path = _resolve_existing_path(rd, u.get("clean_path"), f"step3_crops/clean/{clean_file}")
            ghost_path = _resolve_existing_path(rd, u.get("ghost_path"), f"step3_crops/ghost/{ghost_file}")

            # Resolve window paths safely in case directory moved
            windows: list[dict[str, Any]] = []
            for w in u.get("windows") or []:
                wc = dict(w)
                wf = str(wc.get("file") or "")
                wc["resolved_path"] = str(_resolve_existing_path(rd, wc.get("path"), f"step3_crops/windows/{wf}"))
                windows.append(wc)

            # Merge system priors (step3 carries time_signatures & concert_key_fifths; step2 also has tempos/rehearsal_marks)
            ts_prior = list(s3_sys.get("time_signatures") or s2_sys.get("time_signatures") or [])
            kf_prior = list(s3_sys.get("concert_key_fifths") or s2_sys.get("concert_key_fifths") or [])

            jobs.append(
                Step4UnitJob(
                    unit_key=ukey,
                    layout_run_id=layout_run_id,
                    source_roster_revision=source_rev,
                    page_no=pno,
                    system_idx=sidx,
                    unit_idx=uidx,
                    unit_kind=str(u.get("unit_kind") or "single"),
                    staff_type=str(u.get("staff_type") or "5-line"),
                    is_grand=bool(u.get("is_grand", False)),
                    is_unpitched=_raw_unp,
                    all_rest=bool(u.get("all_rest", False)),
                    label_zh=str(u.get("label_zh") or ""),
                    canonical_instrument=str(u.get("canonical_instrument") or ""),
                    players=[str(x) for x in (u.get("players") or [])],
                    track_ids=tids,
                    transposition_segments=trans_segs,
                    staves=staves,
                    clean_path=clean_path,
                    ghost_path=ghost_path,
                    clean_bbox_px=[int(x) for x in (u.get("clean_bbox_px") or [0, 0, 0, 0])],
                    ghost_bbox_px=[int(x) for x in (u.get("ghost_bbox_px") or [0, 0, 0, 0])],
                    roi_bbox_px=[int(x) for x in (u.get("roi_bbox_px") or [0, 0, 0, 0])],
                    barline_xs=[float(x) for x in (s3_sys.get("barline_xs") or [])],
                    measure_boxes=[[float(a), float(b)] for a, b in (s3_sys.get("measure_boxes") or [])],
                    global_m_start=int(u.get("global_m_start") or s3_sys.get("global_m_start") or 1),
                    global_m_end=int(u.get("global_m_end") or s3_sys.get("global_m_end") or 1),
                    windows=windows,
                    time_signatures_prior=ts_prior,
                    concert_key_fifths_prior=kf_prior,
                    tempos_prior=list(s2_sys.get("tempos") or []),
                    rehearsal_marks_prior=list(s2_sys.get("rehearsal_marks") or []),
                    inline_changes=list(u.get("inline_changes") or []),
                    doubts=list(u.get("doubts") or []),
                    barline_trust=classify_barline_trust(s3_sys),
                    unit_trust=classify_unit_trust(u),
                    system_confidence=str(s3_sys.get("confidence") or ""),
                    is_tab_pair=bool(u.get("is_tab_pair", False) or str(u.get("unit_kind") or "") == "tab-pair"),
                    tab_lines=int(u.get("tab_lines") or 0),
                    band_extension=bool(step3.get("band_extension", step2.get("band_extension", False))),
                    contemporary_extension=bool(
                        step3.get("contemporary_extension", step2.get("contemporary_extension", False))
                    ),
                    metadata=metadata,
                )
            )

    return step2, step3, jobs
