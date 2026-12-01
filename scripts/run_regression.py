"""10-second automated multi-genre regression runner for NoteLens (Step 2 & Step 3).

Usage:
    python scripts/run_regression.py
    python scripts/run_regression.py --with-masks   # also evaluate auto-crop corridor masks vs 35 human-edited units
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.score_cropper import (
    _compute_ink_mask,
    _crop_unit_dual_images,
    _detect_system_measure_grid,
    _estimate_local_paper_bg,
    _group_system_staves_into_units,
)
from app.score_roster import StaffAnchor, _group_staves_into_systems

import os
from app.paths import get_outputs_root, load_local_env

load_local_env()
DEFAULT_BENCHMARK_JSON = Path(
    os.environ.get("NOTELENS_BENCHMARK_JSON") or os.environ.get("IKAYAS_BENCHMARK_JSON") or (get_outputs_root() / "golden_benchmark.json")
)


def _grand_tids_from_roster(st2: dict[str, Any]) -> set[str]:
    out: set[str] = set()
    for t in (st2.get("tracks") or []):
        if not isinstance(t, dict):
            continue
        iname = str(t.get("instrument_name") or t.get("name") or "").lower()
        if (
            t.get("is_grand_staff")
            or t.get("grand_staff_group")
            or any(k in iname for k in ("piano", "钢琴", "organ", "管风琴", "electone", "双排键", "harp", "竖琴", "celesta", "钢片琴"))
        ):
            tid = str(t.get("track_id") or "").strip()
            if tid:
                out.add(tid)
    return out


def run_regression(bench_path: Path, with_masks: bool = False) -> int:
    t0 = time.time()
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    scores = bench.get("scores") or []

    sys_pass = sys_tot = 0
    bar_pass = bar_tot = 0
    bar_x_ok = bar_x_tot = 0
    mask_iou_vals: list[float] = []
    mask_acc_vals: list[float] = []
    total_auto_doubts = 0

    print(f"=== NoteLens Golden Regression ({len(scores)} genres) ===")
    for sc in scores:
        sid = sc["id"]
        cat = sc["category"]
        rdir = Path(sc["run_dir"])
        st2 = json.loads((rdir / "step2_roster.json").read_text(encoding="utf-8"))
        score_mode = str(st2.get("score_mode") or "orchestral")
        uses_ks = bool(st2.get("uses_key_signatures", True))
        grand_tids = _grand_tids_from_roster(st2)

        pages_by_no = {int(p["page_no"]): p for p in (st2.get("pages") or [])}
        sc_sys_ok = sc_sys_tot = 0
        sc_bar_ok = sc_bar_tot = 0
        sc_diffs: list[str] = []

        for pg_gt in (sc.get("pages") or []):
            pno = int(pg_gt["page_no"])
            p = pages_by_no.get(pno)
            if not p:
                sc_diffs.append(f"P{pno}: missing in step2_roster.json")
                continue
            raw_p = rdir / "pages_raw" / f"page_{pno:03d}.png"
            im_rgb = np.asarray(Image.open(raw_p).convert("RGB"))
            gray = cv2.cvtColor(im_rgb, cv2.COLOR_RGB2GRAY)
            gmeta = p.get("geom_meta") or {}
            med_sp = float(gmeta.get("med_sp") or 10.0)
            ref_x0 = float(gmeta.get("ref_x0") or gray.shape[1] * 0.14)
            ref_x1 = float(gmeta.get("ref_x1") or gray.shape[1] * 0.92)

            active_sts = [
                s for s in (p.get("resolved_staves") or [])
                if s.get("status") not in ("false_positive", "ossia_or_cue")
                and not s.get("coords_unknown")
                and s.get("y0") is not None
                and s.get("y1") is not None
            ]

            # Gate 1: Step 2 System Grouping
            anchors = [
                StaffAnchor(
                    staff_id=int(s["staff_id"]),
                    y0=float(s["y0"]),
                    y1=float(s["y1"]),
                    x0=float(s.get("x0") or ref_x0),
                    x1=float(s.get("x1") or ref_x1),
                    sp=float(s.get("sp") or med_sp),
                    system_idx=1,
                    staff_type=str(s.get("staff_type") or "5-line"),
                )
                for s in active_sts
            ]
            _group_staves_into_systems(gray, anchors, med_sp)
            got_nsys = len({a.system_idx for a in anchors})
            exp_nsys = int(pg_gt["system_count"])
            sc_sys_tot += 1
            sys_tot += 1
            if got_nsys == exp_nsys:
                sc_sys_ok += 1
                sys_pass += 1
            else:
                sc_diffs.append(f"P{pno} sys_cnt: got={got_nsys} exp={exp_nsys}")

            # Gate 2: Step 3 Barline Grid
            bg_rgb = _estimate_local_paper_bg(im_rgb, med_sp)
            ink = _compute_ink_mask(gray, cv2.cvtColor(bg_rgb, cv2.COLOR_RGB2GRAY))
            by_sys: dict[int, list[dict[str, Any]]] = {}
            for st in active_sts:
                by_sys.setdefault(int(st.get("system_idx", 1)), []).append(st)
            sy_meta = {int(sy["system_idx"]): sy for sy in (p.get("systems") or [])}

            for sy_gt in (pg_gt.get("systems") or []):
                sidx = int(sy_gt["system_idx"])
                sts = sorted(by_sys.get(sidx) or [], key=lambda s: float(s["y0"]))
                if not sts:
                    continue
                s_ref_x0 = float(np.median([float(s.get("x0") or ref_x0) for s in sts]))
                s_ref_x1 = float(np.median([float(s.get("x1") or ref_x1) for s in sts]))
                s_sp = float(np.median([float(s.get("sp") or med_sp) for s in sts]))
                units = _group_system_staves_into_units(
                    sts, grand_tids, set(), set(), score_mode=score_mode, uses_key_signatures=uses_ks
                )
                gp = []
                for gu in units:
                    if gu.get("is_grand") and len(gu.get("staves") or []) >= 2:
                        g_sts = sorted(gu["staves"], key=lambda s: float(s["y0"]))
                        for gi in range(len(g_sts) - 1):
                            gp.append((float(g_sts[gi]["y1"]), float(g_sts[gi + 1]["y0"])))

                exp_mc = sy_meta.get(sidx, {}).get("measure_count")
                grid = _detect_system_measure_grid(
                    ink, sts, s_ref_x0, s_ref_x1, s_sp,
                    expected_measures=exp_mc,
                    grand_staff_pairs=gp,
                )
                got_bars = len(grid["measure_boxes"])
                gt_bars = int(sy_gt["measure_count"])
                sc_bar_tot += 1
                bar_tot += 1
                if got_bars == gt_bars:
                    sc_bar_ok += 1
                    bar_pass += 1
                    # Also check internal barline X alignment within 1.0*sp
                    gt_xs = sy_gt.get("barline_xs") or []
                    got_xs = grid["barline_xs"]
                    if len(gt_xs) == len(got_xs):
                        for gx, rx in zip(gt_xs[1:-1], got_xs[1:-1]):
                            bar_x_tot += 1
                            if abs(float(gx) - float(rx)) <= max(8.0, s_sp * 1.0):
                                bar_x_ok += 1
                else:
                    sc_diffs.append(
                        f"P{pno}S{sidx} bars: got={got_bars} exp={gt_bars} ({grid['confidence']})"
                    )

            # Optional Gate 3: LIVE re-run _crop_unit_dual_images on every human-edited unit and compare
            # the freshly computed auto-mask directly against the user's hand-corrected mask.png!
            if with_masks and pg_gt.get("human_edited_units"):
                crops_root = rdir / "step3_crops"
                hu_by_uid = {int(h["unit_idx"]): h for h in pg_gt["human_edited_units"]}
                sorted_sids = sorted(by_sys.keys())
                sys_bounds: dict[int, tuple[float, float]] = {}
                sys_units_map: dict[int, list[dict[str, Any]]] = {}
                for _sidx in sorted_sids:
                    _sts = sorted(by_sys[_sidx], key=lambda s: float(s["y0"]))
                    sys_bounds[_sidx] = (min(float(s["y0"]) for s in _sts), max(float(s["y1"]) for s in _sts))
                    sys_units_map[_sidx] = _group_system_staves_into_units(
                        _sts, grand_tids, set(), set(), score_mode=score_mode, uses_key_signatures=uses_ks
                    )
                sys_gt_by_idx = {int(sy["system_idx"]): sy for sy in (pg_gt.get("systems") or [])}
                u_counter = 0
                with tempfile.TemporaryDirectory() as _td:
                    _tdp = Path(_td)
                    for _sub in ("clean", "ghost", "windows", "roi", "masks", "doubts"):
                        (_tdp / _sub).mkdir(parents=True, exist_ok=True)
                    for pos_s, _sidx in enumerate(sorted_sids):
                        _units = sys_units_map[_sidx]
                        _sy_gt = sys_gt_by_idx.get(_sidx) or {}
                        _bxs = _sy_gt.get("barline_xs") or [ref_x0, ref_x1]
                        _grid = {
                            "x_left": float(_bxs[0]),
                            "x_right": float(_bxs[-1]),
                            "barline_xs": list(_bxs),
                            "measure_boxes": [[float(_bxs[i]), float(_bxs[i + 1])] for i in range(len(_bxs) - 1)],
                        }
                        prev_sys_y1 = sys_bounds[sorted_sids[pos_s - 1]][1] if pos_s > 0 else None
                        next_sys_y0 = sys_bounds[sorted_sids[pos_s + 1]][0] if pos_s + 1 < len(sorted_sids) else None
                        prev_sys_last_u = sys_units_map[sorted_sids[pos_s - 1]][-1] if pos_s > 0 and sys_units_map[sorted_sids[pos_s - 1]] else None
                        next_sys_first_u = sys_units_map[sorted_sids[pos_s + 1]][0] if pos_s + 1 < len(sorted_sids) and sys_units_map[sorted_sids[pos_s + 1]] else None
                        for u_pos, _u in enumerate(_units):
                            u_counter += 1
                            if u_counter not in hu_by_uid:
                                continue
                            hu = hu_by_uid[u_counter]
                            gt_mp = crops_root / "masks" / hu["mask_file"]
                            if not gt_mp.is_file():
                                continue
                            prev_u = _units[u_pos - 1] if u_pos > 0 else prev_sys_last_u
                            next_u = _units[u_pos + 1] if u_pos + 1 < len(_units) else next_sys_first_u
                            prev_same = u_pos > 0
                            next_same = (u_pos + 1 < len(_units))
                            _res = _crop_unit_dual_images(
                                im_rgb, gray, bg_rgb, ink, _u, prev_u, next_u,
                                prev_sys_y1, next_sys_y0, _grid, 1,
                                clean_dst=_tdp / "clean" / f"u{u_counter}.png",
                                ghost_dst=_tdp / "ghost" / f"u{u_counter}.png",
                                windows_dir=_tdp / "windows",
                                roi_dir=_tdp / "roi",
                                masks_dir=_tdp / "masks",
                                doubts_dir=_tdp / "doubts",
                                page_no=pno, unit_idx=u_counter,
                                prev_is_same_sys=prev_same, next_is_same_sys=next_same,
                                saved_override=None,
                            )
                            new_auto_mp = _tdp / "masks" / str(_res["auto_mask_file"])
                            gt_om = np.asarray(Image.open(gt_mp).convert("L"))
                            auto_om = np.asarray(Image.open(new_auto_mp).convert("L"))
                            if gt_om.shape != auto_om.shape:
                                continue
                            rh = gt_om.shape[0]
                            oa, ob = hu.get("own_band_roi") or [0, rh - 1]
                            cor_zone = np.ones_like(gt_om, dtype=bool)
                            cor_zone[max(0, int(oa)) : min(rh, int(ob) + 1), :] = False
                            ink_cor = cor_zone & (gt_om > 0)
                            if ink_cor.any():
                                gt_keep = ink_cor & (gt_om == 1)
                                auto_keep = ink_cor & (auto_om == 1)
                                inter = int((gt_keep & auto_keep).sum())
                                union = int((gt_keep | auto_keep).sum())
                                iou = (inter / union) if union > 0 else 1.0
                                acc = float(((auto_om == gt_om) & ink_cor).sum()) / float(ink_cor.sum())
                                mask_iou_vals.append(iou)
                                mask_acc_vals.append(acc)
                            total_auto_doubts += len(_res.get("doubts") or [])

        status = "PASS" if (sc_sys_ok == sc_sys_tot and sc_bar_ok == sc_bar_tot) else "FAIL"
        print(
            f"  [{status}] #{sid} {cat:7s} | sys={sc_sys_ok:2d}/{sc_sys_tot:2d} | bars={sc_bar_ok:2d}/{sc_bar_tot:2d}"
        )
        for df in sc_diffs:
            print(f"         DIFF: {df}")

    elapsed = round(time.time() - t0, 2)
    print("-" * 62)
    print(
        f"SUMMARY ({elapsed}s) | Gate1-Sys: {sys_pass}/{sys_tot} | Gate2-Bars: {bar_pass}/{bar_tot} | Internal-X: {bar_x_ok}/{bar_x_tot}"
    )
    if with_masks and mask_acc_vals:
        print(
            f"Gate3-Corridor (LIVE on {len(mask_acc_vals)} human-edited units): "
            f"mean_pixel_acc={np.mean(mask_acc_vals)*100:.1f}% | mean_keep_IoU={np.mean(mask_iou_vals)*100:.1f}% | auto_doubts={total_auto_doubts}"
        )
    return 0 if (sys_pass == sys_tot and bar_pass == bar_tot) else 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", type=Path, default=DEFAULT_BENCHMARK_JSON)
    ap.add_argument("--with-masks", action="store_true")
    args = ap.parse_args()
    raise SystemExit(run_regression(args.bench, with_masks=args.with_masks))


if __name__ == "__main__":
    main()
