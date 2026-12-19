"""Step 4a: Local Copista-28m pitch/rhythm anchor extraction + Old-Skill zoomed 5-color fine-reading windows."""

from __future__ import annotations

import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app.step4_omr.schema import (
    Step4UnitJob,
    atomic_write_json,
    event_quarters,
    key_sig_alter,
    load_json_if_exists,
    parse_time_sig,
    pitch_from_staff_pos,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
COPISTERIA_SRC = PROJECT_ROOT / "vendor" / "copisteria" / "src"
if str(COPISTERIA_SRC) not in sys.path:
    sys.path.insert(0, str(COPISTERIA_SRC))

DUR_ABBREV: dict[str, str] = {
    "breve": "br",
    "whole": "1",
    "half": "2",
    "quarter": "4",
    "eighth": "8",
    "16th": "16",
    "32nd": "32",
    "64th": "64",
    "128th": "128",
}

# Old-Skill 5-color staff-line guides (top Line 5 -> bottom Line 1)
FIVE_LINE_COLORS: list[tuple[int, int, int]] = [
    (239, 68, 68),    # Line 5 (Top): Red
    (22, 163, 74),    # Line 4: Green
    (37, 99, 235),    # Line 3 (Mid): Blue
    (234, 88, 12),    # Line 2: Orange
    (168, 85, 247),   # Line 1 (Bot): Purple
]

DENSITY_VERSION = 12
WINDOW_PLAN_VERSION = 2


def resolve_c_clef_conflict(prior_clef: str | None, detected_clef: str | None) -> str | None:
    """Protect against Copista's C3 (alto) <-> C4 (tenor) 1-line confusion without blocking
    legitimate clef changes (e.g. Piano F4<->G2, Cello/Bassoon F4<->C4<->G2, Viola C3<->G2)."""
    pc = str(prior_clef or "").strip().upper()
    dc = str(detected_clef or "").strip().upper()
    if not dc:
        return pc or None
    if pc in ("C3", "C4") and dc in ("C3", "C4") and pc != dc:
        return pc
    return dc


def _parse_copista_meter_cls(cls_name: str) -> str | None:
    """Parse Copista meterSig_* class name into canonical time_sig string (e.g. '3/4', '6/8', '5/4', or 'x')."""
    if not cls_name.startswith("meterSig_"):
        return None
    body = cls_name[len("meterSig_"):].strip()
    low = body.lower()
    if low in ("c", "common", "4_4"):
        return "4/4"
    if low in ("cut", "alla_breve", "cut_time"):
        return "2/2"
    m = re.fullmatch(r"(\d+)_(\d+)", body)
    if m:
        return f"{m.group(1)}/{m.group(2)}"
    return "x" if body else None
DENSE_MARK_FAMILIES: set[str] = {
    "dynam",
    "hairpin",
    "trill",
    "mordent",
    "fermata",
    "octave",
    "pedal",
    "arpeg",
    "bTrem",
    "fTrem",
    "gliss",
    "breath",
    "caesura",
}
SUB16_TYPES: set[str] = {"16th", "32nd", "64th", "128th", "256", "512"}
SUB32_TYPES: set[str] = {"32nd", "64th", "128th", "256", "512"}


def _ensure_copista_env() -> None:
    os.environ.setdefault("PYTHONUTF8", "1")
    os.environ.setdefault("COPISTERIA_DETECTOR", "28m")
    os.environ.setdefault("COPISTERIA_ONSET", "1")
    os.environ.setdefault("COPISTERIA_RHYTHM", "1")


def _load_font(size: int) -> Any:
    for fname in (
        "arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "DejaVuSans.ttf",
        "consola.ttf",
    ):
        try:
            return ImageFont.truetype(fname, size)
        except Exception:
            continue
    return ImageFont.load_default()


def _map_x_to_measure(
    x_page: float,
    measure_boxes: list[list[float]],
    global_m_start: int,
) -> tuple[int, int]:
    """Return (global_m, bar_in_system) for a page-space X coordinate."""
    if not measure_boxes:
        return global_m_start, 1
    for idx, (mx0, mx1) in enumerate(measure_boxes):
        if mx0 - 2.0 <= x_page <= mx1 + 2.0:
            return global_m_start + idx, idx + 1
    best_i = min(
        range(len(measure_boxes)),
        key=lambda i: min(abs(x_page - measure_boxes[i][0]), abs(x_page - measure_boxes[i][1])),
    )
    return global_m_start + best_i, best_i + 1


def _match_copista_staves_to_job(
    cop_staves: list[Any],
    job: Step4UnitJob,
    scale: float,
    pad_y: int,
) -> tuple[dict[int, int], list[dict[str, Any]]]:
    """Match Copista staff indices (0-based) to job.staves staff_local_idx (1-based) by Y-center."""
    clean_y0_page = float(job.clean_bbox_px[1])
    priors = [
        (st.staff_local_idx, st, 0.5 * ((st.y0 - clean_y0_page) + (st.y1 - clean_y0_page)))
        for st in job.staves
    ]
    cop_info = []
    for ci, cst in enumerate(cop_staves):
        cy_clean = (0.5 * (float(cst.y0) + float(cst.y1)) - pad_y) / scale
        y0_clean = (float(cst.y0) - pad_y) / scale
        y1_clean = (float(cst.y1) - pad_y) / scale
        sp_clean = float(cst.sp) / scale
        cop_info.append((ci, cst, cy_clean, y0_clean, y1_clean, sp_clean))

    cop_to_local: dict[int, int] = {}
    matched_list: list[dict[str, Any]] = []
    used_cop: set[int] = set()

    for local_idx, st_prior, prior_cy in priors:
        prior_y0 = float(st_prior.y0 - clean_y0_page)
        prior_y1 = float(st_prior.y1 - clean_y0_page)
        prior_sp = float(st_prior.sp)
        best = None
        best_dist = 1e9
        for item in cop_info:
            ci, cst, cy_c, y0_c, y1_c, sp_c = item
            if ci in used_cop:
                continue
            d = abs(cy_c - prior_cy)
            if d < best_dist:
                best_dist = d
                best = item
        if best is not None and best_dist <= max(45.0, 5.0 * prior_sp):
            ci, cst, cy_c, y0_c, y1_c, sp_c = best
            used_cop.add(ci)
            cop_to_local[ci] = local_idx
            # Guard against Copista staff-line collapse / half-sp hallucination on dense low-sp orchestral scans:
            # Step 3 already measured exact full-page (y0, y1, sp); reject Copista geometry if sp deviates >14%
            # or y0/y1 shifts >0.45*sp, and fall back to Step 3 geometry while keeping all Copista detections!
            sp_ok = (prior_sp <= 0.0) or (abs(sp_c - prior_sp) <= max(1.2, 0.14 * prior_sp))
            y0_ok = abs(y0_c - prior_y0) <= max(3.5, 0.45 * max(prior_sp, 6.0))
            y1_ok = abs(y1_c - prior_y1) <= max(3.5, 0.45 * max(prior_sp, 6.0))
            if sp_ok and y0_ok and y1_ok:
                matched_list.append({
                    "staff_local_idx": local_idx,
                    "staff_id": st_prior.staff_id,
                    "copista_staff_idx": ci,
                    "y0_clean": round(y0_c, 2),
                    "y1_clean": round(y1_c, 2),
                    "sp": round(sp_c, 2),
                    "geom_fallback": False,
                    "prior_clef": st_prior.clef,
                    "prior_fifths": st_prior.key_fifths,
                    "staff_lines": int(getattr(st_prior, "staff_lines", 5) or 5),
                })
            else:
                matched_list.append({
                    "staff_local_idx": local_idx,
                    "staff_id": st_prior.staff_id,
                    "copista_staff_idx": ci,
                    "y0_clean": round(prior_y0, 2),
                    "y1_clean": round(prior_y1, 2),
                    "sp": round(prior_sp, 2),
                    "geom_fallback": True,
                    "prior_clef": st_prior.clef,
                    "prior_fifths": st_prior.key_fifths,
                    "staff_lines": int(getattr(st_prior, "staff_lines", 5) or 5),
                })
        else:
            matched_list.append({
                "staff_local_idx": local_idx,
                "staff_id": st_prior.staff_id,
                "copista_staff_idx": None,
                "y0_clean": round(prior_y0, 2),
                "y1_clean": round(prior_y1, 2),
                "sp": round(prior_sp, 2),
                "geom_fallback": True,
                "prior_clef": st_prior.clef,
                "prior_fifths": st_prior.key_fifths,
                "staff_lines": int(getattr(st_prior, "staff_lines", 5) or 5),
            })

    for ci, cst, cy_c, _, _, _ in cop_info:
        if ci not in cop_to_local and priors:
            nearest_local = min(priors, key=lambda p: abs(p[2] - cy_c))[0]
            cop_to_local[ci] = nearest_local

    return cop_to_local, matched_list


def _fit_tilted_staff_lines_from_clean(
    clean_path: Path,
    staves_matched: list[dict[str, Any]],
    *,
    expected_slope: float | None = None,
) -> None:
    """Measure local 5-line staff positions across 5 horizontal bands of `clean.png` to handle:
    1) slightly tilted old scans (e.g. 0.3°-1.2° skew causing 5-12px Y drift from left to right), and
    2) cases where Step 3 or Copista missed 1 of the 5 staff lines or collapsed `sp`.
    Updates each 5-line staff entry in-place with `y0_slope`, `y0_intercept`, and `use_local_tilt`."""
    if not staves_matched or not clean_path or not Path(clean_path).is_file():
        return
    import math
    try:
        arr = np.asarray(Image.open(clean_path).convert("L"), dtype=np.uint8)
    except Exception:
        return
    if arr.ndim != 2:
        return
    H, W = arr.shape
    if W < 120 or H < 30:
        return

    # Build 5 horizontal bands across the body of the strip (avoiding extreme margins)
    x_min = max(40, int(round(0.05 * W)))
    x_max = min(W - 10, int(round(0.96 * W)))
    if x_max <= x_min + 60:
        return
    n_bands = 5
    band_edges = np.linspace(x_min, x_max, n_bands + 1)
    bands = [(int(round(band_edges[i])), int(round(band_edges[i + 1]))) for i in range(n_bands)]

    # Reference median sp across all 5-line staves in this unit (helps recover if 1 staff missed its 5th line)
    sps_5 = [float(sm.get("sp") or 0.0) for sm in staves_matched if int(sm.get("staff_lines") or 5) == 5 and float(sm.get("sp") or 0.0) >= 5.0]
    med_sp_u = float(np.median(sps_5)) if sps_5 else 10.0

    dark_mask = (arr < 185).astype(np.float32)

    for sm in staves_matched:
        if int(sm.get("staff_lines") or 5) != 5:
            continue
        sp_ref = float(sm.get("sp") or med_sp_u or 10.0)
        if sp_ref < 5.0:
            sp_ref = med_sp_u
        y0_ref = float(sm.get("y0_clean") or 0.0)
        y1_ref = float(sm.get("y1_clean") or (y0_ref + 4.0 * sp_ref))
        # Per-pixel vertical thin-ridge filter: true 1-2px horizontal staff lines have white space +-r px above/below,
        # whereas thick 6-10px double-beams below/above a staff are solid black across +-r px and get suppressed ~8x!
        r_thin = max(2, min(4, int(round(0.32 * max(sp_ref, med_sp_u)))))
        up_r = np.zeros_like(dark_mask)
        dn_r = np.zeros_like(dark_mask)
        up_r[r_thin:, :] = dark_mask[:-r_thin, :]
        dn_r[:-r_thin, :] = dark_mask[r_thin:, :]
        thin_mask = dark_mask * (1.0 - 0.5 * (up_r + dn_r))

        # Search window: allow +-1.6*sp_ref vertical shift and 0.85x..1.32x sp (catches 4-line -> 5-line recovery & 1-line beam slip)
        sp_lo = max(5.5, min(sp_ref, med_sp_u) * 0.85)
        sp_hi = max(sp_ref, med_sp_u) * 1.32
        sp_grid = np.linspace(sp_lo, sp_hi, max(12, int(round((sp_hi - sp_lo) * 4.0)) + 1))

        band_pts: list[tuple[float, float, float, float]] = []  # (xc, best_y0, best_sp, score)
        for xa, xb in bands:
            if xb <= xa + 24:
                continue
            row_d = dark_mask[:, xa:xb].mean(axis=1)
            row_t = thin_mask[:, xa:xb].mean(axis=1)
            # Peak-preserving [0.15, 0.70, 0.15] kernel handles sub-pixel tilt without creating flat +-1px plateaus
            row_tm = 0.70 * row_t + 0.15 * np.roll(row_t, 1) + 0.15 * np.roll(row_t, -1)
            row_tm[0] = row_t[0]
            row_tm[-1] = row_t[-1]
            row_dm = np.maximum(row_d, np.maximum(np.roll(row_d, 1), np.roll(row_d, -1)))
            row_dm[0] = row_d[0]
            row_dm[-1] = row_d[-1]
            _y_rad = 3.0 if len(staves_matched) == 1 else 1.6
            y_lo = max(1, int(math.floor(y0_ref - _y_rad * max(sp_ref, med_sp_u))))
            y_hi = min(H - 2, int(math.ceil(y0_ref + _y_rad * max(sp_ref, med_sp_u))))
            if y_hi <= y_lo:
                continue
            best_sc = -1.0
            best_y0 = y0_ref
            best_sp = sp_ref
            for sp_c in sp_grid:
                y_max_c = min(y_hi, int(math.floor(H - 1 - 4.0 * sp_c)))
                if y_max_c < y_lo:
                    continue
                ys = np.arange(y_lo, y_max_c + 1, dtype=np.float32)
                # 5-line thin-ridge comb + minimum-of-5-lines gate (rejects [4 staff lines + 1 thick beam] aliases!)
                t_sum = np.zeros_like(ys)
                t_min = np.full_like(ys, 1e9)
                d_sum = np.zeros_like(ys)
                for k_l in range(5):
                    idx_l = np.rint(ys + k_l * sp_c).astype(np.int32)
                    tv = row_tm[idx_l]
                    t_sum += tv
                    t_min = np.minimum(t_min, tv)
                    d_sum += row_dm[idx_l]
                s_sum = np.zeros_like(ys)
                for k_s in range(4):
                    idx_s = np.rint(ys + (k_s + 0.5) * sp_c).astype(np.int32)
                    s_sum += row_t[idx_s]
                thin_mean = t_sum * 0.20
                raw_mean = d_sum * 0.20
                gap_thin = s_sum * 0.25
                # Mild prior preference only breaks near-ties; never overrides a clear thin-ridge 5-line match
                prior_pen = 0.0012 * np.abs(ys - y0_ref) + 0.012 * abs(sp_c - sp_ref) / max(sp_ref, 1.0)
                scores = 0.65 * thin_mean + 0.35 * t_min - 0.35 * gap_thin - prior_pen
                bi = int(np.argmax(scores))
                sc_val = float(scores[bi])
                if sc_val > best_sc and float(raw_mean[bi]) >= 0.36 and float(t_min[bi]) >= 0.14:
                    best_sc = sc_val
                    best_y0 = float(ys[bi])
                    best_sp = float(sp_c)
            if best_sc >= 0.15:
                band_pts.append((0.5 * (xa + xb), best_y0, best_sp, best_sc))

        if len(band_pts) < 2:
            continue

        # Robust RANSAC-style 2-point consensus linear fit y0(x) = slope * x + intercept:
        # Rejects any 1-line-jumped outlier band (e.g. a rest/beam band jumping +1*sp at the right end)
        # while still supporting real 1.0°-2.0° tilted phone photos cleanly!
        sp_fit = float(np.median([p[2] for p in band_pts]))
        xs_arr = np.array([p[0] for p in band_pts], dtype=np.float64)
        ys_arr = np.array([p[1] for p in band_pts], dtype=np.float64)
        sc_arr = np.array([p[3] for p in band_pts], dtype=np.float64)
        tol_in = max(2.2, 0.25 * sp_fit)

        if len(band_pts) >= 3:
            best_key = None
            best_pair_fit: tuple[float, float] | None = None
            for a_i in range(len(band_pts)):
                for b_i in range(a_i + 1, len(band_pts)):
                    dx_ab = xs_arr[b_i] - xs_arr[a_i]
                    if abs(dx_ab) < 80.0:
                        continue
                    sl_ab = float((ys_arr[b_i] - ys_arr[a_i]) / dx_ab)
                    if abs(sl_ab) > 0.035:
                        continue
                    ic_ab = float(ys_arr[a_i] - sl_ab * xs_arr[a_i])
                    res_ab = np.abs(ys_arr - (sl_ab * xs_arr + ic_ab))
                    mask_in = res_ab <= tol_in
                    n_in = int(np.sum(mask_in))
                    if n_in < 2:
                        continue
                    # Prefer most inlier bands, highest summed thin-ridge score, and closeness to expected_slope (or flatter)
                    ref_sl = expected_slope if expected_slope is not None else 0.0
                    key = (n_in, round(float(np.sum(sc_arr[mask_in])), 3), -abs(sl_ab - ref_sl))
                    if best_key is None or key > best_key:
                        best_key = key
                        # Refit median intercept on inliers
                        best_pair_fit = (sl_ab, float(np.median(ys_arr[mask_in] - sl_ab * xs_arr[mask_in])))
            if best_pair_fit is None:
                continue
            slope, intercept = best_pair_fit
        else:
            dx_ab = xs_arr[1] - xs_arr[0]
            if abs(dx_ab) < 80.0:
                continue
            slope = float((ys_arr[1] - ys_arr[0]) / dx_ab)
            intercept = float(ys_arr[0] - slope * xs_arr[0])

        # Same-page median slope regularization: if >=3 sibling staves on the SAME page already agree on
        # expected_slope and this single staff's slope deviates by >0.007 (e.g. beam slip on right half),
        # re-fit intercept at expected_slope using the highest-scoring inlier band cluster (zero impact on
        # genuinely skewed 1.5° phone photos where all staves on the page share the same expected_slope!).
        if expected_slope is not None and abs(slope - expected_slope) > 0.007:
            best_ic_key = None
            best_ic_val = None
            for idx_b in range(len(band_pts)):
                ic_cand = float(ys_arr[idx_b] - expected_slope * xs_arr[idx_b])
                res_c = np.abs(ys_arr - (expected_slope * xs_arr + ic_cand))
                m_c = res_c <= tol_in
                n_c = int(np.sum(m_c))
                if n_c >= 2:
                    ck = (n_c, float(np.sum(sc_arr[m_c])))
                    if best_ic_key is None or ck > best_ic_key:
                        best_ic_key = ck
                        best_ic_val = float(np.median(ys_arr[m_c] - expected_slope * xs_arr[m_c]))
            if best_ic_val is not None:
                slope = float(expected_slope)
                intercept = best_ic_val

        if abs(slope) > 0.035 or sp_fit < 5.0:
            continue

        # Verify residuals on inlier bands
        resids = np.abs(ys_arr - (slope * xs_arr + intercept))
        inliers = int(np.sum(resids <= tol_in))
        if inliers < 2:
            continue

        y0_mid = slope * (0.5 * W) + intercept
        total_tilt_px = abs(slope * W)
        sp_changed = abs(sp_fit - sp_ref) >= max(0.75, 0.08 * sp_ref)
        y0_changed = abs(y0_mid - y0_ref) >= max(2.2, 0.25 * sp_ref)

        sm["y0_slope"] = round(slope, 6)
        sm["y0_intercept"] = round(intercept, 2)
        if bool(sm.get("geom_fallback")) or total_tilt_px >= 2.0 or sp_changed or y0_changed:
            sm["sp"] = round(sp_fit, 2)
            sm["y0_clean"] = round(y0_mid, 2)
            sm["y1_clean"] = round(y0_mid + 4.0 * sp_fit, 2)
            sm["use_local_tilt"] = True


_DECODE_ACCID_MAP: dict[str, tuple[str, str, float]] = {
    "accid_natural": ("", "natural", 0.0),
    "accid_sharp": ("#", "sharp", 0.0),
    "accid_flat": ("b", "flat", 0.46),
    "accid_dsharp": ("##", "double-sharp", 0.0),
    "accid_dflat": ("bb", "flat-flat", 0.46),
}
_DECODE_ALT_TO_NUM: dict[str, float] = {"": 0.0, "#": 1.0, "b": -1.0, "##": 2.0, "bb": -2.0}
_DECODE_ALTER_KEEP_P = 0.97


def _apply_safe_decode_alters(
    anchors: list[dict[str, Any]],
    printed_accid_boxes: list[tuple[float, float, float, str, float]],
    prior_by_local: dict[int, Any],
    avg_sp_u: float,
    *,
    incremental_only: bool = False,
) -> int:
    """Port of Copista's native _decode_alters with dense-chord ambiguity & neural-conflict guards.
    Binds printed accidentals (natural/sharp/flat/dsharp/dflat) 1-to-1 to their nearest right-side
    notehead using Copista's exact ACC_ANCHOR vertical alignment (flat bowl +0.46*sp) and tight
    dy <= 0.45*sp window, rescuing printed naturals dropped when Copista's alter head outputs None.
    Ambiguous dense-chord bindings or high-confidence neural disagreements are flagged via
    `accid_conflict` for targeted micro-zoom verification instead of blindly propagating errors."""
    if not anchors or not printed_accid_boxes:
        return 0
    note_idxs = [i for i, a in enumerate(anchors) if a.get("kind") == "note" and a.get("pitch_draft")]
    if not note_idxs:
        return 0

    pairs: list[tuple[float, int, int, str, str, float, float, float]] = []
    for gi, (acx, acy, ax1, acls, aconf) in enumerate(printed_accid_boxes):
        spec = _DECODE_ACCID_MAP.get(acls)
        if spec is None or aconf < 0.42:
            continue
        sym_s, xml_name, y_off = spec
        for ni in note_idxs:
            a = anchors[ni]
            st_k = int(a.get("staff") or 1)
            sp = prior_by_local[st_k].sp if st_k in prior_by_local else avg_sp_u
            sp = max(6.0, float(sp))
            ay = acy + y_off * sp
            ncx = float(a.get("cx_clean") or 0.0)
            ncy = float(a.get("cy_clean") or 0.0)
            nx0 = float(a.get("x0_clean") if a.get("x0_clean") is not None else (ncx - 0.5 * sp))
            gap = nx0 - ax1
            dx_c = ncx - acx
            dy = abs(ncy - ay)
            if (-0.5 * sp < gap < 4.8 * sp or 0.25 * sp <= dx_c <= 5.0 * sp) and dx_c > 0.15 * sp and dy <= 0.46 * sp:
                cost = 3.0 * (dy / sp) + max(0.0, gap) / sp
                pairs.append((cost, gi, ni, sym_s, xml_name, aconf, dy / sp, ay))

    pairs.sort(key=lambda t: t[0])
    used_g: set[int] = set()
    used_n: set[int] = set()
    updated = 0

    for _cost, gi, ni, sym_s, xml_name, aconf, dy_sp, ay in pairs:
        if gi in used_g or ni in used_n:
            continue
        a = anchors[ni]
        if incremental_only and a.get("printed_accid_bound"):
            used_g.add(gi)
            used_n.add(ni)
            continue
        used_g.add(gi)
        used_n.add(ni)

        m_p = re.fullmatch(r"([A-G])([#b]*)(-?\d+)", str(a.get("pitch_draft") or ""))
        if not m_p:
            continue
        step_k, cur_alt_s, oct_k = m_p.group(1), m_p.group(2), m_p.group(3)
        st_k = int(a.get("staff") or 1)
        gm_k = int(a.get("global_m") or 0)
        sp = max(6.0, float(prior_by_local[st_k].sp if st_k in prior_by_local else avg_sp_u))
        ncx = float(a.get("cx_clean") or 0.0)

        # Dense-chord ambiguity guard: check if another notehead in the same simultaneous chord
        # sits nearly equidistant vertically from this accidental glyph (classic 2nd-interval cluster)
        close_mates: list[int] = []
        for ni2 in note_idxs:
            if ni2 == ni:
                continue
            a2 = anchors[ni2]
            if int(a2.get("global_m") or 0) != gm_k or int(a2.get("staff") or 1) != st_k:
                continue
            if abs(float(a2.get("cx_clean") or 0.0) - ncx) <= 1.35 * sp:
                dy2_sp = abs(float(a2.get("cy_clean") or 0.0) - ay) / sp
                if dy2_sp <= 0.68 and abs(dy2_sp - dy_sp) < 0.22:
                    close_mates.append(ni2)
        if close_mates and dy_sp > 0.18:
            a["accid_conflict"] = "dense_chord_ambiguous"
            for ni2 in close_mates:
                anchors[ni2].setdefault("accid_conflict", "dense_chord_ambiguous")

        # Neural vs Glyph agreement check (ALTER_KEEP_P = 0.97)
        cur_num = _DECODE_ALT_TO_NUM.get(cur_alt_s, 0.0)
        rule_num = _DECODE_ALT_TO_NUM.get(sym_s, 0.0)
        alt_p = float(a.get("copista_alter_p") or 0.0)
        raw_alt = a.get("copista_alter_raw")
        if rule_num != cur_num and raw_alt is not None and alt_p >= _DECODE_ALTER_KEEP_P and aconf < 0.85:
            a["accid_conflict"] = f"neural_{cur_alt_s or 'nat'}_vs_glyph_{xml_name}"
            continue

        a["printed_accid_bound"] = printed_accid_boxes[gi][3]
        if rule_num != cur_num:
            a["pitch_draft"] = f"{step_k}{sym_s}{oct_k}"
            a["accidental_draft"] = xml_name
            if incremental_only:
                a["accid_rescan_added"] = True
            updated += 1
        elif not a.get("accidental_draft") and aconf >= 0.70:
            # Preserve explicit printed cautionary accidental (e.g. printed natural/sharp matching current pitch)
            a["accidental_draft"] = xml_name
    return updated


def _extract_5line_anchors(
    job: Step4UnitJob,
    rd: Any,
    scale: float,
    pad_x: int,
    pad_y: int,
    *,
    dets: list[dict[str, Any]] | None = None,
    expected_slope: float | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract note/rest anchors directly from Copista Reading (rd.layout + rd.tok)."""
    from copisteria import write as cop_write

    L = rd.layout
    cop_to_local, staves_matched = _match_copista_staves_to_job(L.staves, job, scale, pad_y)
    _fit_tilted_staff_lines_from_clean(job.clean_path, staves_matched, expected_slope=expected_slope)
    prior_by_local = {st.staff_local_idx: st for st in job.staves}
    sm_by_local = {int(sm["staff_local_idx"]): sm for sm in staves_matched if sm.get("staff_local_idx") is not None}
    clean_x0_page = float(job.clean_bbox_px[0])

    # Collect raw YOLO double-accidental boxes (accid_dflat / accid_dsharp), side-by-side paired flats
    # (two printed `b` glyphs forming `bb` with a slight engraving gap), and abnormally wide flats,
    # because Copista's sequence decoder often normalizes bb/## down to single flat/sharp!
    avg_sp_u = max(6.0, sum(st.sp for st in job.staves) / max(1, len(job.staves)))
    double_acc_boxes: list[tuple[float, float, str, float]] = []
    single_flat_boxes: list[tuple[float, float, float, float]] = []  # (cx, cy, w, conf)
    notehead_pts: list[tuple[float, float]] = []
    printed_accid_boxes: list[tuple[float, float, float, str, float]] = []  # (cx, cy, x1, cls_d, conf)
    for d_raw in (dets or []):
        cls_d = str(d_raw.get("cls") or "")
        conf_d = float(d_raw.get("conf") or d_raw.get("p") or 0.0)
        box_d = d_raw.get("xyxy") or [0, 0, 0, 0]
        if len(box_d) < 4:
            continue
        cx_d = (0.5 * (float(box_d[0]) + float(box_d[2])) - pad_x) / scale
        cy_d = (0.5 * (float(box_d[1]) + float(box_d[3])) - pad_y) / scale
        x1_d = (float(box_d[2]) - pad_x) / scale
        w_d = (float(box_d[2]) - float(box_d[0])) / scale
        if cls_d.startswith("notehead") and conf_d >= 0.25:
            notehead_pts.append((cx_d, cy_d))
        elif cls_d.startswith("accid_") and cls_d != "accid_ks" and conf_d >= 0.30:
            printed_accid_boxes.append((cx_d, cy_d, x1_d, cls_d, conf_d))
        if cls_d == "accid_dflat" and conf_d >= 0.35:
            double_acc_boxes.append((cx_d, cy_d, "flat-flat", conf_d))
        elif cls_d == "accid_dsharp" and conf_d >= 0.35:
            double_acc_boxes.append((cx_d, cy_d, "double-sharp", conf_d))
        elif cls_d == "accid_flat" and conf_d >= 0.25:
            single_flat_boxes.append((cx_d, cy_d, w_d, conf_d))
            _wide_flat_ratio = 1.52 if avg_sp_u < 11.0 else 1.32
            if w_d >= _wide_flat_ratio * avg_sp_u:
                # Wide flat box (>=1.32 sp on clean scans / >=1.52 sp on low-sp scans): suspect double-flat bb
                double_acc_boxes.append((cx_d, cy_d, "flat-flat", min(conf_d, 0.55)))

    # Side-by-side paired `accid_flat` detector (two adjacent flats at the exact same staff height
    # with no notehead between them -> mathematically guaranteed double-flat `bb` across publishers)
    single_flat_boxes.sort(key=lambda t: t[0])
    used_flat_idx: set[int] = set()
    for i_f in range(len(single_flat_boxes)):
        if i_f in used_flat_idx:
            continue
        cx1, cy1, _w1, cf1 = single_flat_boxes[i_f]
        best_j: int | None = None
        best_dx = 1e9
        for j_f in range(i_f + 1, len(single_flat_boxes)):
            if j_f in used_flat_idx:
                continue
            cx2, cy2, _w2, cf2 = single_flat_boxes[j_f]
            dx_f = cx2 - cx1
            if dx_f > 1.55 * avg_sp_u:
                break
            if dx_f < 0.50 * avg_sp_u:
                continue
            if abs(cy2 - cy1) > 0.35 * avg_sp_u:
                continue
            if max(cf1, cf2) < 0.70 or min(cf1, cf2) < 0.30:
                continue
            mid_y = 0.5 * (cy1 + cy2)
            blocked_by_note = any(
                cx1 < nx < cx2 and abs(ny - mid_y) <= 1.2 * avg_sp_u
                for nx, ny in notehead_pts
            )
            if blocked_by_note:
                continue
            # Exclude two-voice unison split where two same-pitch noteheads sit immediately right (each with its own single flat)
            unison_right_notes = sum(
                1 for nx, ny in notehead_pts
                if cx2 < nx <= cx2 + 3.0 * avg_sp_u and abs(ny - mid_y) <= 0.55 * avg_sp_u
            )
            if unison_right_notes >= 2:
                continue
            if dx_f < best_dx:
                best_dx = dx_f
                best_j = j_f
        if best_j is not None:
            cx2, cy2, _w2, cf2 = single_flat_boxes[best_j]
            used_flat_idx.add(i_f)
            used_flat_idx.add(best_j)
            double_acc_boxes.append((0.5 * (cx1 + cx2), 0.5 * (cy1 + cy2), "flat-flat", max(cf1, cf2)))

    clefs_by_cop_staff: dict[int, list[tuple[float, str]]] = {}
    naturals_by_staff_m: set[tuple[int, int]] = set()
    natural_events_by_staff_m: dict[tuple[int, int], list[tuple[float, int]]] = {}
    for s in L.syms:
        if not cop_write._real(rd, s.i):
            continue
        r = rd.tok.get(s.i)
        if not r:
            continue
        cls_v = r["cls"]["v"]
        if cop_write._fam(cls_v) == "clef":
            ccode = cop_write._clef_of_cls(cls_v)
            if ccode:
                clefs_by_cop_staff.setdefault(s.staff, []).append((float(s.cx), ccode))
        elif cls_v == "accid_natural":
            cx_n_clean = (float(s.cx) - pad_x) / scale
            cy_n_clean = (float(s.cy) - pad_y) / scale
            cx_n = cx_n_clean + clean_x0_page
            gm_n, _ = _map_x_to_measure(cx_n, job.measure_boxes, job.global_m_start)
            naturals_by_staff_m.add((s.staff, gm_n))
            # Bind each printed natural sign to its exact geometric staff_pos & x so recovery
            # only affects the matching diatonic step to its right (never unrelated pitches in the bar!).
            _loc_st_n = cop_to_local.get(s.staff, 1)
            _sm_n = sm_by_local.get(int(_loc_st_n))
            _nat_pos_v = r.get("pos", {}).get("v")
            if _sm_n is not None:
                _sp_n = max(4.0, float(_sm_n.get("sp") or 0.0))
                if _sm_n.get("use_local_tilt") and _sm_n.get("y0_slope") is not None and _sm_n.get("y0_intercept") is not None:
                    _ymid_n = float(_sm_n["y0_slope"]) * cx_n_clean + float(_sm_n["y0_intercept"]) + 2.0 * _sp_n
                else:
                    _ymid_n = 0.5 * (float(_sm_n.get("y0_clean") or 0.0) + float(_sm_n.get("y1_clean") or 0.0))
                _nat_pos = int(round((_ymid_n - cy_n_clean) / (0.5 * _sp_n)))
            elif isinstance(_nat_pos_v, (int, float)):
                _nat_pos = int(_nat_pos_v)
            else:
                _nat_pos = 0
            natural_events_by_staff_m.setdefault((s.staff, gm_n), []).append((cx_n_clean, _nat_pos))
    for clist in clefs_by_cop_staff.values():
        clist.sort(key=lambda t: t[0])

    # Guard against C3 (alto) <-> C4 (tenor) 1-line confusion using Step 2/3 verified roster clef,
    # while preserving all legitimate clef switches (F4<->G2, F4<->C4, C3<->G2, etc.).
    for cop_si, clist in clefs_by_cop_staff.items():
        local_si = cop_to_local.get(cop_si, 1)
        st_pr = prior_by_local.get(local_si)
        pr_clef = st_pr.clef if st_pr else None
        if pr_clef in ("C3", "C4") and clist:
            clefs_by_cop_staff[cop_si] = [
                (cx_v, resolve_c_clef_conflict(pr_clef, cc_v) or cc_v)
                for cx_v, cc_v in clist
            ]

    for sm in staves_matched:
        ci = sm.get("copista_staff_idx")
        clist = clefs_by_cop_staff.get(ci) if ci is not None else None
        sm["detected_clef"] = clist[0][1] if clist else None

    raw_anchors: list[dict[str, Any]] = []
    for s in L.syms:
        if not cop_write._real(rd, s.i):
            continue
        r = rd.tok.get(s.i)
        if not r:
            continue
        cls_v = r["cls"]["v"]
        fam = cop_write._fam(cls_v)
        if fam not in ("note", "rest"):
            continue

        cx_clean = (float(s.cx) - pad_x) / scale
        cy_clean = (float(s.cy) - pad_y) / scale
        x_page = cx_clean + clean_x0_page
        global_m, bar_in_sys = _map_x_to_measure(x_page, job.measure_boxes, job.global_m_start)

        local_staff = cop_to_local.get(s.staff, 1)
        st_prior = prior_by_local.get(local_staff)
        prior_clef = st_prior.clef if st_prior else ("F4" if local_staff == 2 and job.is_grand else "G2")
        prior_fifths = st_prior.key_fifths if st_prior else 0

        active_clef = prior_clef
        for cl_x, cl_code in clefs_by_cop_staff.get(s.staff, []):
            if cl_x < float(s.cx):
                active_clef = cl_code

        ntype = cop_write._type_of(cls_v) or "quarter"
        dots = int(r.get("dots", {}).get("v") or 0)
        voice_raw = int(r.get("voice", {}).get("v") or 1)
        voice_banked = voice_raw if local_staff == 1 else (local_staff - 1) * 4 + voice_raw
        tup_v = r.get("tup", {}).get("v")
        tuplet_draft = None
        if isinstance(tup_v, str) and ":" in tup_v:
            try:
                a_s, b_s = tup_v.split(":", 1)
                tuplet_draft = {"actual": int(a_s), "normal": int(b_s)}
            except Exception:
                pass
        elif tup_v and str(tup_v) not in ("none", "1", "0"):
            try:
                av = int(tup_v)
                if av >= 2:
                    nv = 2 if av == 3 else (4 if av in (5, 6, 7) else 2)
                    tuplet_draft = {"actual": av, "normal": nv}
            except Exception:
                pass

        conf = round(float(getattr(s, "p", 0.0)), 3)

        if fam == "rest":
            raw_anchors.append({
                "global_m": global_m,
                "bar_in_system": bar_in_sys,
                "staff": local_staff,
                "voice": voice_banked,
                "kind": "rest",
                "cx_clean": round(cx_clean, 1),
                "cy_clean": round(cy_clean, 1),
                "staff_pos": None,
                "pitch_draft": None,
                "accidental_draft": None,
                "type_draft": ntype,
                "dots": dots,
                "tuplet_draft": tuplet_draft,
                "chord": False,
                "grace": False,
                "stem": None,
                "ties_draft": [],
                "conf": conf,
            })
        else:
            pos_v = int(r.get("pos", {}).get("v") or 0)
            # Geometric staff_pos sanity guard: prevents Copista cross-staff transformer glitches
            # (e.g. assigning pos=+24 / Ebb8 to a Staff 1 notehead sitting directly on Line 1 = pos -4).
            _sm_cur = sm_by_local.get(int(local_staff))
            if _sm_cur is not None:
                _sp_cur = max(4.0, float(_sm_cur.get("sp") or 0.0))
                if _sm_cur.get("use_local_tilt") and _sm_cur.get("y0_slope") is not None and _sm_cur.get("y0_intercept") is not None:
                    _y0_at_x = float(_sm_cur["y0_slope"]) * cx_clean + float(_sm_cur["y0_intercept"])
                    _ymid_cur = _y0_at_x + 2.0 * _sp_cur
                else:
                    _ymid_cur = 0.5 * (float(_sm_cur.get("y0_clean") or 0.0) + float(_sm_cur.get("y1_clean") or 0.0))
                _geom_pos = int(round((_ymid_cur - cy_clean) / (0.5 * _sp_cur)))
                _is_real_tilt = bool(_sm_cur.get("use_local_tilt")) and abs(float(_sm_cur.get("y0_slope") or 0.0)) >= 0.0025
                # On flat scans, engravers often stretch ledger-line spacing slightly (>1.0*sp);
                # do not let a 1-step linear extrapolation drift overwrite Copista's ledger-line reader at |pos| >= 7!
                _use_geom = (
                    _is_real_tilt
                    or abs(pos_v - _geom_pos) >= 4
                    or (bool(_sm_cur.get("geom_fallback")) and (abs(_geom_pos) <= 6 or abs(pos_v - _geom_pos) >= 2))
                )
                if _use_geom:
                    pos_v = _geom_pos
            alt_v = r.get("alter", {}).get("v")
            raw_cop_alter: float | None = float(alt_v) if isinstance(alt_v, (int, float)) else None
            _nat_ev_list = natural_events_by_staff_m.get((s.staff, global_m)) or []
            _sp_nat = max(6.0, float((_sm_cur or {}).get("sp") or avg_sp_u))
            # Pitch-and-x bound natural match: either immediately preceded by a natural within ±1 half-space
            # OR carried forward in the same measure on the exact same diatonic step (same staff_pos mod 7)
            bar_has_nat: bool = any(
                (
                    (-0.5 * _sp_nat <= (cx_clean - n_cx) <= 2.8 * _sp_nat and abs(n_pos - pos_v) <= 1)
                    or (n_cx <= cx_clean + 0.5 * _sp_nat and (n_pos == pos_v or (n_pos - pos_v) % 7 == 0))
                )
                for n_cx, n_pos in _nat_ev_list
            )
            explicit_alt: float | None = None
            acc_draft: str | None = None
            if raw_cop_alter is not None:
                explicit_alt = raw_cop_alter
                if explicit_alt == 1.0:
                    acc_draft = "sharp"
                elif explicit_alt == -1.0:
                    acc_draft = "flat"
                elif explicit_alt == 2.0:
                    acc_draft = "double-sharp"
                elif explicit_alt == -2.0:
                    acc_draft = "flat-flat"
                elif explicit_alt == 0.0:
                    p_tmp = pitch_from_staff_pos(active_clef, pos_v, prior_fifths, explicit_alter=0.0)
                    if key_sig_alter(p_tmp[0], prior_fifths) != 0:
                        if bar_has_nat:
                            acc_draft = "natural"
                        else:
                            # No printed natural sign detected in this bar: trust Step 2 key signature instead of Copista 0-default
                            explicit_alt = None

            pitch_str = pitch_from_staff_pos(active_clef, pos_v, prior_fifths, explicit_alter=explicit_alt)
            is_chord = float(r.get("chord", 0.0) or 0.0) > 0.5
            grace_v = str(r.get("grace", {}).get("v") or "none")
            is_grace = grace_v != "none"
            raw_stem_v = s.attrs.get("stem_dir") if isinstance(s.attrs, dict) else None
            stem_both = (raw_stem_v == "both")
            stem_v = raw_stem_v if raw_stem_v in ("up", "down") else None
            ties_d = ["start"] if float(r.get("tie", 0.0) or 0.0) > 0.5 else []
            alter_p = float(r.get("alter", {}).get("p") or 0.0) if isinstance(r.get("alter"), dict) else 0.0
            onset_raw = r.get("onset")
            onset_draft = round(float(onset_raw), 4) if isinstance(onset_raw, (int, float)) else None
            s_box = getattr(s, "box", None)
            x0_clean_n = round((float(s_box[0]) - pad_x) / scale, 1) if (s_box is not None and len(s_box) >= 4) else round(cx_clean - 0.5 * _sp_nat, 1)

            raw_anchors.append({
                "global_m": global_m,
                "bar_in_system": bar_in_sys,
                "staff": local_staff,
                "voice": voice_banked,
                "kind": "note",
                "cx_clean": round(cx_clean, 1),
                "cy_clean": round(cy_clean, 1),
                "x0_clean": x0_clean_n,
                "staff_pos": pos_v,
                "pitch_draft": pitch_str,
                "accidental_draft": acc_draft,
                "copista_alter_raw": raw_cop_alter,
                "copista_alter_p": round(alter_p, 3),
                "bar_has_natural": bar_has_nat,
                "double_accid_suspect": None,
                "type_draft": ntype,
                "dots": dots,
                "tuplet_draft": tuplet_draft,
                "chord": is_chord,
                "grace": is_grace,
                "stem": stem_v,
                "stem_both": stem_both,
                "onset_draft": onset_draft,
                "ties_draft": ties_d,
                "conf": conf,
            })

    raw_anchors.sort(key=lambda a: (a["global_m"], a["staff"], a["cx_clean"], a["cy_clean"]))

    # Fix chord ordering & chord flags per (global_m, staff):
    # Cluster simultaneous noteheads within <= 0.75*sp horizontally, sort bottom-to-top (-cy_clean),
    # and enforce chord=False on the first note and chord=True on subsequent simultaneous notes
    # (prevents upper notehead with slightly smaller cx from carrying chord=True onto the previous beat!).
    reordered: list[dict[str, Any]] = []
    by_ms: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for a in raw_anchors:
        by_ms.setdefault((int(a["global_m"]), int(a["staff"])), []).append(a)

    for (gm_k, st_k), items in sorted(by_ms.items()):
        st_sp = prior_by_local[st_k].sp if st_k in prior_by_local else 10.0
        chord_dx = max(4.5, 0.75 * st_sp)
        clusters: list[list[dict[str, Any]]] = []
        for a in items:
            if (
                a["kind"] == "note"
                and not a.get("grace")
                and clusters
                and clusters[-1][0]["kind"] == "note"
                and not clusters[-1][0].get("grace")
                and clusters[-1][0]["voice"] == a["voice"]
                and abs(a["cx_clean"] - clusters[-1][0]["cx_clean"]) <= chord_dx
                and abs(a["cy_clean"] - clusters[-1][0]["cy_clean"]) >= 0.35 * st_sp
            ):
                clusters[-1].append(a)
            else:
                clusters.append([a])
        for cl in clusters:
            if len(cl) >= 2:
                # Bottom-to-top (largest cy_clean first)
                cl.sort(key=lambda x: -x["cy_clean"])
                cl[0]["chord"] = False
                for extra in cl[1:]:
                    extra["chord"] = True
            else:
                cl[0]["chord"] = False
            reordered.extend(cl)

    raw_anchors = reordered

    # 1-to-1 nearest-notehead binding for detected/paired/wide double-accidentals:
    # Each accidental box binds ONLY to its single closest notehead to the right so a wide flat
    # on one note (e.g. Eb5) can NEVER spill onto the immediately following note (e.g. F5).
    if double_acc_boxes:
        assigned_anchor_idxs: set[int] = set()
        for da_cx, da_cy, da_kind, da_conf in sorted(double_acc_boxes, key=lambda t: -t[3]):
            best_idx: int | None = None
            best_dist = 1e9
            for idx_a, a_cand in enumerate(raw_anchors):
                if idx_a in assigned_anchor_idxs or a_cand.get("kind") != "note":
                    continue
                st_i_a = int(a_cand.get("staff") or 1)
                st_sp_a = prior_by_local[st_i_a].sp if st_i_a in prior_by_local else avg_sp_u
                dx = float(a_cand.get("cx_clean") or 0.0) - da_cx
                dy = abs(float(a_cand.get("cy_clean") or 0.0) - da_cy)
                if 0.35 * st_sp_a <= dx <= 4.0 * st_sp_a and dy <= 1.25 * st_sp_a:
                    dist = dx + 1.8 * dy
                    if dist < best_dist:
                        best_dist = dist
                        best_idx = idx_a
            if best_idx is not None:
                assigned_anchor_idxs.add(best_idx)
                a_hit = raw_anchors[best_idx]
                if da_conf >= 0.78:
                    m_p_h = re.fullmatch(r"([A-G])([#b]*)(-?\d+)", str(a_hit.get("pitch_draft") or ""))
                    if m_p_h:
                        new_alt_s = "bb" if da_kind == "flat-flat" else "##"
                        a_hit["pitch_draft"] = f"{m_p_h.group(1)}{new_alt_s}{m_p_h.group(3)}"
                        a_hit["accidental_draft"] = da_kind
                        a_hit["double_accid_suspect"] = None
                elif a_hit.get("accidental_draft") != da_kind:
                    a_hit["double_accid_suspect"] = da_kind

    # Exclude key-signature glyphs that Copista's sequence reader classified as accid_ks
    _ks_pts: list[tuple[float, float]] = []
    for _s_ks in L.syms:
        if not cop_write._real(rd, _s_ks.i):
            continue
        _r_ks = rd.tok.get(_s_ks.i)
        if _r_ks and _r_ks["cls"]["v"] == "accid_ks":
            _ks_pts.append(((float(_s_ks.cx) - pad_x) / scale, (float(_s_ks.cy) - pad_y) / scale))
    if _ks_pts and printed_accid_boxes:
        printed_accid_boxes = [
            b for b in printed_accid_boxes
            if not any(abs(b[0] - kx) <= 0.7 * avg_sp_u and abs(b[1] - ky) <= 0.7 * avg_sp_u for kx, ky in _ks_pts)
        ]

    # Ported Copista _decode_alters: bind printed accidentals (especially naturals dropped when
    # raw_cop_alter is None) 1-to-1 to their exact notehead before in-measure carry-over!
    _apply_safe_decode_alters(raw_anchors, printed_accid_boxes, prior_by_local, avg_sp_u)

    # Standard Western in-measure accidental carry-over within the same (global_m, staff, step, octave):
    # Propagate explicit accidentals (bb / ## / # / b / natural) left-to-right to subsequent same-pitch
    # noteheads in the same bar unless a fresh DIFFERENT printed accidental box cancels/restores it
    # (e.g. a printed `#` on beat 3 canceling an earlier `natural` on beat 1 in E major!).
    _ACC_DRAFT_TO_SYM = {
        "natural": "",
        "sharp": "#",
        "flat": "b",
        "double-sharp": "##",
        "flat-flat": "bb",
    }
    _CLS_TO_SYM = {
        "accid_natural": "",
        "accid_sharp": "#",
        "accid_flat": "b",
        "accid_dsharp": "##",
        "accid_dflat": "bb",
    }
    active_acc_by_key: dict[tuple[int, int, str, int], str] = {}
    for a in raw_anchors:
        if a.get("kind") != "note":
            continue
        m_p = re.fullmatch(r"([A-G])([#b]*)(-?\d+)", str(a.get("pitch_draft") or ""))
        if not m_p:
            continue
        step_k, alt_s, oct_k = m_p.group(1), m_p.group(2), int(m_p.group(3))
        st_k = int(a.get("staff") or 1)
        gm_k = int(a.get("global_m") or 0)
        key_da = (gm_k, st_k, step_k, oct_k)
        st_sp_k = prior_by_local[st_k].sp if st_k in prior_by_local else avg_sp_u
        cx_a = float(a.get("cx_clean") or 0.0)
        cy_a = float(a.get("cy_clean") or 0.0)
        nearby_acc_syms: set[str] = set()
        has_fresh_printed_acc = False
        for px_a, py_a, _x1_a, c_a, _cf_a in printed_accid_boxes:
            dx_a = cx_a - px_a
            dy_a = abs(cy_a - py_a)
            if 0.35 * st_sp_k <= dx_a <= 2.6 * st_sp_k and dy_a <= 1.25 * st_sp_k:
                has_fresh_printed_acc = True
                if dy_a <= 0.85 * st_sp_k and c_a in _CLS_TO_SYM:
                    nearby_acc_syms.add(_CLS_TO_SYM[c_a])
        if nearby_acc_syms:
            a["nearby_printed_acc_syms"] = sorted(nearby_acc_syms)

        acc_d_k = str(a.get("accidental_draft") or "").strip().lower()
        is_ambig_src = (str(a.get("accid_conflict") or "") == "dense_chord_ambiguous")
        has_bound_glyph = bool(a.get("printed_accid_bound"))
        neural_sure = float(a.get("copista_alter_p") or 0.0) >= _DECODE_ALTER_KEEP_P
        if key_da in active_acc_by_key and not has_bound_glyph and not has_fresh_printed_acc and not neural_sure:
            # Standard notation carry-over from an earlier printed accidental overrides low-conf neural guesses
            carry_alt = active_acc_by_key[key_da]
            a["pitch_draft"] = f"{step_k}{carry_alt}{oct_k}"
            a["accidental_draft"] = None
        elif acc_d_k in _ACC_DRAFT_TO_SYM:
            if not is_ambig_src and (has_bound_glyph or has_fresh_printed_acc or neural_sure or key_da not in active_acc_by_key):
                active_acc_by_key[key_da] = _ACC_DRAFT_TO_SYM[acc_d_k]
        elif alt_s in ("bb", "##"):
            if not is_ambig_src:
                active_acc_by_key[key_da] = alt_s
        elif key_da in active_acc_by_key:
            carry_alt = active_acc_by_key[key_da]
            # Cancel carry-over if a fresh printed accidental of a DIFFERENT kind sits right before this note
            # (or any fresh printed accidental for double-accid bb/## regression guard).
            canceled = any(sym != carry_alt for sym in nearby_acc_syms) or (
                carry_alt in ("bb", "##") and has_fresh_printed_acc
            )
            if canceled:
                active_acc_by_key.pop(key_da, None)
            else:
                a["pitch_draft"] = f"{step_k}{carry_alt}{oct_k}"
                a["accidental_draft"] = None

    # Chord-aware ties_draft validation & pairing: check matching pitch in the NEXT onset (not next
    # chord note!) and emit ["stop"] on the matching next-onset anchor so Phase 1 never loses chord ties.
    by_staff: dict[int, list[dict[str, Any]]] = {}
    for a in raw_anchors:
        by_staff.setdefault(int(a["staff"]), []).append(a)
    for st_list in by_staff.values():
        onsets_st: list[list[dict[str, Any]]] = []
        for a in st_list:
            if a.get("kind") == "note" and a.get("chord") and onsets_st and onsets_st[-1][0].get("kind") == "note":
                onsets_st[-1].append(a)
            else:
                onsets_st.append([a])
        for oi, grp in enumerate(onsets_st):
            nxt_grp = onsets_st[oi + 1] if oi + 1 < len(onsets_st) else None
            nxt_by_p: dict[str, dict[str, Any]] = {}
            if nxt_grp:
                for nb in nxt_grp:
                    if nb.get("kind") == "note" and nb.get("pitch_draft"):
                        nxt_by_p.setdefault(str(nb["pitch_draft"]), nb)
            for a in grp:
                if not a.get("ties_draft"):
                    continue
                if "start" in a["ties_draft"]:
                    p_cur = str(a.get("pitch_draft") or "")
                    mate = nxt_by_p.get(p_cur)
                    if mate is not None:
                        mt = list(mate.get("ties_draft") or [])
                        if "stop" not in mt:
                            mate["ties_draft"] = ["stop"] + mt
                    else:
                        a["ties_draft"] = [t for t in a["ties_draft"] if t != "start"]

    for aid, a in enumerate(raw_anchors, start=1):
        a["anchor_id"] = aid

    # Export ALL Copista-detected clefs (both bar-start and mid-bar!) mapped to (global_m, staff, before_anchor_id)
    detected_clef_events: list[dict[str, Any]] = []
    for cop_st, clist in clefs_by_cop_staff.items():
        local_st = cop_to_local.get(cop_st, 1)
        st_anchors = by_staff.get(local_st) or []
        for cl_x_raw, cl_code in clist:
            cx_c = (float(cl_x_raw) - pad_x) / scale
            x_page = cx_c + clean_x0_page
            gm_c, bi_c = _map_x_to_measure(x_page, job.measure_boxes, job.global_m_start)
            # Find first note anchor in this measure & staff to the right of this clef
            m_st_anchors = [a for a in st_anchors if a["global_m"] == gm_c]
            first_after = next((a for a in m_st_anchors if a["cx_clean"] >= cx_c - 2.0), None)
            first_in_bar = m_st_anchors[0] if m_st_anchors else None
            is_bar_start = (first_after is None) or (first_in_bar is not None and first_after["anchor_id"] == first_in_bar["anchor_id"])
            # Courtesy cautionary clef at the very right edge of bar gm_c (after its last note)
            # belongs to the START of the next measure (gm_c + 1), e.g. M17 trailing G2 -> M18 entry G2!
            if m_st_anchors and cx_c > m_st_anchors[-1]["cx_clean"] + 2.0:
                gm_next = int(gm_c) + 1
                if gm_next <= int(job.global_m_end):
                    detected_clef_events.append({
                        "global_m": gm_next,
                        "bar_in_system": int(bi_c) + 1,
                        "staff": local_st,
                        "clef": cl_code,
                        "cx_clean": round(cx_c, 1),
                        "is_bar_start": True,
                        "before_anchor_id": None,
                        "courtesy_from_prev_bar": True,
                    })
                continue
            detected_clef_events.append({
                "global_m": gm_c,
                "bar_in_system": bi_c,
                "staff": local_st,
                "clef": cl_code,
                "cx_clean": round(cx_c, 1),
                "is_bar_start": is_bar_start,
                "before_anchor_id": None if is_bar_start else (first_after["anchor_id"] if first_after else None),
            })

    # Also extract Copista-detected bar-head key signatures & time signatures (valuable when Step 2 ran local_only)
    detected_key_by_local: dict[int, int] = {}
    detected_ts_by_local: dict[int, list[dict[str, Any]]] = {}
    for cop_st_idx, local_st_idx in cop_to_local.items():
        if cop_st_idx >= len(L.staves):
            continue
        st_obj = L.staves[cop_st_idx]
        for b_i, bar_si in enumerate(getattr(st_obj, "bars", []) or []):
            br = rd.tok.get(bar_si)
            if not isinstance(br, dict):
                continue
            kv = (br.get("key") or {}).get("v") if isinstance(br.get("key"), dict) else None
            if kv is not None and local_st_idx not in detected_key_by_local:
                try:
                    detected_key_by_local[local_st_idx] = int(kv)
                except (TypeError, ValueError):
                    pass
            tv = (br.get("time") or {}).get("v") if isinstance(br.get("time"), dict) else None
            if tv:
                ts_s = str(tv).strip()
                if parse_time_sig(ts_s) is not None:
                    # Map bar index to global_m approximately using measure_boxes
                    exp_mc = len(job.measure_boxes) if getattr(job, "measure_boxes", None) else max(1, int(job.global_m_end) - int(job.global_m_start) + 1)
                    gm_t = job.global_m_start + min(b_i, max(0, exp_mc - 1))
                    detected_ts_by_local.setdefault(local_st_idx, []).append({"global_m": gm_t, "value": ts_s})

    # Store per-unit detected_clef_events, key_fifths & time_sigs on staves_matched
    for sm in staves_matched:
        ls = sm["staff_local_idx"]
        sm["clef_events"] = [ce for ce in detected_clef_events if ce["staff"] == ls]
        if ls in detected_key_by_local:
            sm["detected_key_fifths"] = detected_key_by_local[ls]
        if ls in detected_ts_by_local:
            sm["detected_time_sigs"] = detected_ts_by_local[ls]

    return staves_matched, raw_anchors


def _measure_boxes_sig(job: Step4UnitJob) -> list[list[int]]:
    """Compact deterministic signature of Step 3 measure boxes so any step3-fix barline edit
    automatically invalidates cached Step 4a anchors/windows for affected units."""
    return [[int(round(float(x0))), int(round(float(x1)))] for x0, x1 in (job.measure_boxes or [])]


def _rescue_dense_measures_with_copista(
    job: Step4UnitJob,
    raw_im: Image.Image,
    staves_matched: list[dict[str, Any]],
    anchors_by_m: dict[int, list[dict[str, Any]]],
    density_by_m: dict[int, dict[str, Any]],
    full_omr_w: int,
    model: Any,
    cop_pipe: Any,
    read_revised: Any,
    tmp_dir: Path,
) -> bool:
    """Targeted 1-bar / sub-chunk multi-scale Copista-28m rescue pass for high-ink under-detected bars.

    When a full-system strip is wide (>1500px), YOLOv7's internal inference letterbox downscales the
    strip, crushing dense 2nd-interval chords (e.g. Oboe M7: 0->20+ notes) and tall ledger-line runs
    (e.g. Flute M6: 19->28 notes). Cropping ONLY suspected bars (auto-splitting ultra-wide boxes if
    a barline was missed) to <=1280px width recovers full native Copista resolution at $0 API cost.
    Mutates `anchors_by_m` in place and returns True if any bar was improved.
    """
    from copisteria import write as cop_write

    if not job.measure_boxes or not staves_matched or job.is_unpitched or is_tab_pair_job(job):
        return False
    if str(job.staff_type or "").strip().lower() != "5-line":
        return False

    sps_valid = [float(sm.get("sp") or 0.0) for sm in staves_matched if float(sm.get("sp") or 0.0) >= 5.0]
    real_sp = float(np.median(sps_valid)) if sps_valid else max(6.0, sum(st.sp for st in job.staves) / max(1, len(job.staves)))
    clean_x0_page = float(job.clean_bbox_px[0])
    W, H = raw_im.size

    prior_by_local = {st.staff_local_idx: st for st in job.staves}
    sm_by_local = {int(sm["staff_local_idx"]): sm for sm in staves_matched if sm.get("staff_local_idx") is not None}

    def _staff_y_mid_at(sm_d: dict[str, Any], cx_c: float) -> tuple[float, float]:
        sp_v = max(4.0, float(sm_d.get("sp") or real_sp))
        if sm_d.get("use_local_tilt") and sm_d.get("y0_slope") is not None and sm_d.get("y0_intercept") is not None:
            y0_v = float(sm_d["y0_slope"]) * cx_c + float(sm_d["y0_intercept"])
            return y0_v + 2.0 * sp_v, sp_v
        ym = 0.5 * (float(sm_d.get("y0_clean") or 0.0) + float(sm_d.get("y1_clean") or 0.0))
        return ym, sp_v

    def _nearest_local_staff(cx_c: float, cy_c: float) -> int:
        best_ls = 1
        best_d = 1e9
        for ls, sm_d in sm_by_local.items():
            ym, _ = _staff_y_mid_at(sm_d, cx_c)
            d = abs(cy_c - ym)
            if d < best_d:
                best_d = d
                best_ls = ls
        return best_ls

    def _active_clef_at(ls: int, cx_c: float) -> str:
        st_pr = prior_by_local.get(ls)
        clef_v = st_pr.clef if st_pr else ("F4" if ls == 2 and job.is_grand else "G2")
        sm_d = sm_by_local.get(ls) or {}
        for ce in (sm_d.get("clef_events") or []):
            if float(ce.get("cx_clean") or 0.0) < cx_c and ce.get("clef"):
                clef_v = str(ce["clef"])
        return clef_v

    improved_any = False

    # Estimate this unit's bare staff-line ink baseline scaled to `real_sp` so small cue staves
    # (sp~7px where 5 bare 2px lines alone take ~0.35 ink) and bold/aged scans NEVER trigger
    # false per-bar CPU rescues on normal/whole-rest bars!
    _base_cap_emp = min(0.44, max(0.26, 2.6 / max(5.0, real_sp)))
    _base_cap_all = min(0.40, max(0.22, 2.3 / max(5.0, real_sp)))
    _all_ink_s = [float((density_by_m.get(job.global_m_start + i) or {}).get("ink_ratio_staff") or 0.0) for i in range(len(job.measure_boxes))]
    _empty_ink_s = [
        float((density_by_m.get(job.global_m_start + i) or {}).get("ink_ratio_staff") or 0.0)
        for i in range(len(job.measure_boxes))
        if sum(1 for a in (anchors_by_m.get(job.global_m_start + i) or []) if a.get("kind") == "note") == 0
        or int((density_by_m.get(job.global_m_start + i) or {}).get("det_mrest_count") or 0) >= 1
    ]
    if _empty_ink_s:
        base_ink_s = min(min(_empty_ink_s), _base_cap_emp)
    elif _all_ink_s:
        base_ink_s = min(min(_all_ink_s) * 0.85, _base_cap_all)
    else:
        base_ink_s = 0.12

    _n_st_u = max(1, len(job.staves))
    _dense_note_thr = 14 if _n_st_u == 1 else (12 * _n_st_u)

    for mi, (mx0_p, mx1_p) in enumerate(job.measure_boxes):
        gm = job.global_m_start + mi
        d = density_by_m.get(gm) or {}
        orig_ancs = anchors_by_m.get(gm) or []
        orig_note_n = sum(1 for a in orig_ancs if a.get("kind") == "note")
        ink_s = float(d.get("ink_ratio_staff") or 0.0)
        ink_c = float(d.get("ink_ratio_corridor") or 0.0)
        det_mrest = int(d.get("det_mrest_count") or 0)
        exc_s = max(0.0, ink_s - base_ink_s)

        is_zero_miss = (orig_note_n == 0) and (det_mrest == 0) and (
            exc_s >= 0.10
            or (ink_s >= max(0.28, base_ink_s + 0.08) and ink_c >= 0.10)
        )
        is_dense_wide = (full_omr_w > 1500) and (
            (orig_note_n >= _dense_note_thr and (exc_s >= 0.14 or (exc_s >= 0.08 and ink_c >= 0.18)))
            or (1 <= orig_note_n <= 4 and det_mrest == 0 and exc_s >= 0.15 and ink_c >= 0.12)
        )
        if not (is_zero_miss or is_dense_wide):
            continue

        bx0 = max(0, int(round(mx0_p - clean_x0_page)) - int(round(1.0 * real_sp)))
        bx1 = min(W, int(round(mx1_p - clean_x0_page)) + int(round(1.0 * real_sp)))
        if bx1 <= bx0 + 24:
            continue

        # Prepend left clef/key header for non-first bars so Copista sees a proper staff onset
        hdr_w = 0
        hdr_im: Image.Image | None = None
        if mi > 0 and bx0 >= 45:
            hdr_w = min(int(round(max(72.0, 9.5 * real_sp))), bx0)
            if hdr_w >= 32:
                hdr_im = raw_im.crop((0, 0, hdr_w, H))
            else:
                hdr_w = 0

        # Multi-scale sweep: 15px sweet spot first; only run extra scales when evidence warrants it
        if is_zero_miss:
            target_sps = [15.0, 11.0, 19.0] if exc_s >= 0.14 else [15.0, 11.0]
        else:
            target_sps = [15.0, 18.5]
        best_bar_ancs: list[dict[str, Any]] | None = None
        best_bar_note_n = orig_note_n

        for tgt_sp in target_sps:
            sc = tgt_sp / real_sp
            if sc < 0.7 or sc > 3.2:
                continue

            # Auto-split ultra-wide bars (e.g. missed barline merging 2 bars) into <=1300px chunks so YOLOv7 never downscales
            max_body_raw = max(80, int(math.floor((1300.0 / sc) - hdr_w)))
            bar_w_raw = bx1 - bx0
            chunks: list[tuple[int, int]] = []
            if bar_w_raw <= max_body_raw:
                chunks.append((bx0, bx1))
            else:
                ov = int(round(3.0 * real_sp))
                step_c = max(60, max_body_raw - ov)
                cx_cur = bx0
                while cx_cur < bx1:
                    cx_end = min(bx1, cx_cur + max_body_raw)
                    chunks.append((cx_cur, cx_end))
                    if cx_end >= bx1:
                        break
                    cx_cur += step_c

            cand_ancs: list[dict[str, Any]] = []
            for ch_i, (cx0, cx1) in enumerate(chunks):
                body_im = raw_im.crop((cx0, 0, cx1, H))
                if hdr_im is not None:
                    comb = Image.new("L", (hdr_w + body_im.width, H), 255)
                    comb.paste(hdr_im, (0, 0))
                    comb.paste(body_im, (hdr_w, 0))
                    used_hdr = hdr_w
                else:
                    comb = body_im
                    used_hdr = 0

                omr_w = max(1, int(round(comb.width * sc)))
                omr_h = max(1, int(round(comb.height * sc)))
                omr_im = comb.resize((omr_w, omr_h), Image.Resampling.LANCZOS) if abs(sc - 1.0) > 1e-3 else comb
                px = 60
                py = max(110, int(round(omr_h * 0.25)))
                cv = Image.new("L", (omr_w + 2 * px, omr_h + 2 * py), 255)
                cv.paste(omr_im, (px, py))
                tp = tmp_dir / f"{job.unit_key}_r_m{gm}_{int(tgt_sp)}_{ch_i}.png"
                for _sc_old in tmp_dir.glob(f"{tp.stem}.*"):
                    try:
                        _sc_old.unlink(missing_ok=True)
                    except OSError:
                        pass
                try:
                    cv.save(tp)
                    dets_r, cands_r, feats_r = cop_pipe.inputs(tp, model)
                    rd_r = read_revised(
                        dets_r, cv.width, cv.height, model,
                        device="cpu", attention=False, image=cv, cands=cands_r, feats=feats_r,
                    )
                except Exception:
                    continue
                finally:
                    for _sc_old in tmp_dir.glob(f"{tp.stem}.*"):
                        try:
                            _sc_old.unlink(missing_ok=True)
                        except OSError:
                            pass

                # Collect printed natural signs inside this chunk
                nat_staves: set[int] = set()
                for s in rd_r.layout.syms:
                    if not cop_write._real(rd_r, s.i):
                        continue
                    r = rd_r.tok.get(s.i)
                    if r and r["cls"]["v"] == "accid_natural":
                        cx_in = (float(s.cx) - px) / sc
                        if cx_in >= used_hdr - 2.0:
                            cx_c = cx0 + (cx_in - used_hdr)
                            cy_c = (float(s.cy) - py) / sc
                            nat_staves.add(_nearest_local_staff(cx_c, cy_c))

                for s in rd_r.layout.syms:
                    if not cop_write._real(rd_r, s.i):
                        continue
                    r = rd_r.tok.get(s.i)
                    if not r:
                        continue
                    cls_v = r["cls"]["v"]
                    fam = cop_write._fam(cls_v)
                    if fam not in ("note", "rest"):
                        continue
                    cx_in = (float(s.cx) - px) / sc
                    if cx_in < used_hdr - 2.0:
                        continue  # skip prepended header symbols
                    cx_clean = cx0 + (cx_in - used_hdr)
                    cy_clean = (float(s.cy) - py) / sc
                    x_page = cx_clean + clean_x0_page
                    if not (mx0_p - 2.5 <= x_page <= mx1_p + 2.5):
                        continue

                    local_staff = _nearest_local_staff(cx_clean, cy_clean)
                    st_prior = prior_by_local.get(local_staff)
                    prior_fifths = st_prior.key_fifths if st_prior else 0
                    active_clef = _active_clef_at(local_staff, cx_clean)
                    ntype = cop_write._type_of(cls_v) or "quarter"
                    dots = int(r.get("dots", {}).get("v") or 0)
                    voice_raw = int(r.get("voice", {}).get("v") or 1)
                    voice_banked = voice_raw if local_staff == 1 else (local_staff - 1) * 4 + voice_raw
                    tup_v = r.get("tup", {}).get("v")
                    tuplet_draft = None
                    if isinstance(tup_v, str) and ":" in tup_v:
                        try:
                            a_s, b_s = tup_v.split(":", 1)
                            tuplet_draft = {"actual": int(a_s), "normal": int(b_s)}
                        except Exception:
                            pass
                    elif tup_v and str(tup_v) not in ("none", "1", "0"):
                        try:
                            av = int(tup_v)
                            if av >= 2:
                                nv = 2 if av == 3 else (4 if av in (5, 6, 7) else 2)
                                tuplet_draft = {"actual": av, "normal": nv}
                        except Exception:
                            pass
                    conf = round(float(getattr(s, "p", 0.0)), 3)

                    if fam == "rest":
                        cand_ancs.append({
                            "global_m": gm,
                            "bar_in_system": mi + 1,
                            "staff": local_staff,
                            "voice": voice_banked,
                            "kind": "rest",
                            "cx_clean": round(cx_clean, 1),
                            "cy_clean": round(cy_clean, 1),
                            "staff_pos": None,
                            "pitch_draft": None,
                            "accidental_draft": None,
                            "type_draft": ntype,
                            "dots": dots,
                            "tuplet_draft": tuplet_draft,
                            "chord": False,
                            "grace": False,
                            "stem": None,
                            "ties_draft": [],
                            "conf": conf,
                        })
                    else:
                        sm_cur = sm_by_local.get(local_staff)
                        if sm_cur is not None:
                            ym_c, sp_c = _staff_y_mid_at(sm_cur, cx_clean)
                            pos_v = int(round((ym_c - cy_clean) / (0.5 * sp_c)))
                        else:
                            pos_v = int(r.get("pos", {}).get("v") or 0)

                        alt_v = r.get("alter", {}).get("v")
                        explicit_alt: float | None = None
                        acc_draft: str | None = None
                        if isinstance(alt_v, (int, float)):
                            explicit_alt = float(alt_v)
                            if explicit_alt == 1.0:
                                acc_draft = "sharp"
                            elif explicit_alt == -1.0:
                                acc_draft = "flat"
                            elif explicit_alt == 2.0:
                                acc_draft = "double-sharp"
                            elif explicit_alt == -2.0:
                                acc_draft = "flat-flat"
                            elif explicit_alt == 0.0:
                                p_tmp = pitch_from_staff_pos(active_clef, pos_v, prior_fifths, explicit_alter=0.0)
                                if key_sig_alter(p_tmp[0], prior_fifths) != 0:
                                    if local_staff in nat_staves:
                                        acc_draft = "natural"
                                    else:
                                        explicit_alt = None

                        pitch_str = pitch_from_staff_pos(active_clef, pos_v, prior_fifths, explicit_alter=explicit_alt)
                        is_chord = float(r.get("chord", 0.0) or 0.0) > 0.5
                        grace_v = str(r.get("grace", {}).get("v") or "none")
                        is_grace = grace_v != "none"
                        raw_stem_r = s.attrs.get("stem_dir") if isinstance(s.attrs, dict) else None
                        stem_both_r = (raw_stem_r == "both")
                        stem_v = raw_stem_r if raw_stem_r in ("up", "down") else None
                        ties_d = ["start"] if float(r.get("tie", 0.0) or 0.0) > 0.5 else []
                        alt_p_r = float(r.get("alter", {}).get("p") or 0.0) if isinstance(r.get("alter"), dict) else 0.0
                        onset_raw_r = r.get("onset")
                        onset_draft_r = round(float(onset_raw_r), 4) if isinstance(onset_raw_r, (int, float)) else None
                        sb_r = getattr(s, "box", None)
                        x0_clean_r = round(cx0 + ((float(sb_r[0]) - px) / sc - used_hdr), 1) if (sb_r is not None and len(sb_r) >= 4) else round(cx_clean - 0.5 * real_sp, 1)

                        cand_ancs.append({
                            "global_m": gm,
                            "bar_in_system": mi + 1,
                            "staff": local_staff,
                            "voice": voice_banked,
                            "kind": "note",
                            "cx_clean": round(cx_clean, 1),
                            "cy_clean": round(cy_clean, 1),
                            "x0_clean": x0_clean_r,
                            "staff_pos": pos_v,
                            "pitch_draft": pitch_str,
                            "accidental_draft": acc_draft,
                            "copista_alter_raw": float(alt_v) if isinstance(alt_v, (int, float)) else None,
                            "copista_alter_p": round(alt_p_r, 3),
                            "double_accid_suspect": None,
                            "type_draft": ntype,
                            "dots": dots,
                            "tuplet_draft": tuplet_draft,
                            "chord": is_chord,
                            "grace": is_grace,
                            "stem": stem_v,
                            "stem_both": stem_both_r,
                            "onset_draft": onset_draft_r,
                            "ties_draft": ties_d,
                            "conf": conf,
                            "rescued_1bar": True,
                        })

            # Deduplicate chunk-overlap duplicates (keep higher confidence)
            if len(chunks) > 1 and cand_ancs:
                cand_ancs.sort(key=lambda a: -float(a.get("conf") or 0.0))
                dedup: list[dict[str, Any]] = []
                for a in cand_ancs:
                    if any(
                        a.get("kind") == b.get("kind")
                        and abs(float(a["cx_clean"]) - float(b["cx_clean"])) < 0.70 * real_sp
                        and abs(float(a["cy_clean"]) - float(b["cy_clean"])) < 0.70 * real_sp
                        for b in dedup
                    ):
                        continue
                    dedup.append(a)
                cand_ancs = dedup

            cand_ancs.sort(key=lambda a: (int(a["staff"]), float(a["cx_clean"]), -float(a["cy_clean"])))
            # Re-cluster simultaneous chord noteheads after cx sorting so an upper notehead with slightly
            # smaller cx never carries chord=True onto the preceding beat (creating fake 3-note + 1-note chords!)
            chord_dx_r = max(4.5, 0.75 * real_sp)
            reord_c: list[dict[str, Any]] = []
            clusters_r: list[list[dict[str, Any]]] = []
            for a in cand_ancs:
                if (
                    a.get("kind") == "note"
                    and not a.get("grace")
                    and clusters_r
                    and clusters_r[-1][0].get("kind") == "note"
                    and not clusters_r[-1][0].get("grace")
                    and int(clusters_r[-1][0].get("staff") or 1) == int(a.get("staff") or 1)
                    and int(clusters_r[-1][0].get("voice") or 1) == int(a.get("voice") or 1)
                    and abs(float(a["cx_clean"]) - float(clusters_r[-1][0]["cx_clean"])) <= chord_dx_r
                    and abs(float(a["cy_clean"]) - float(clusters_r[-1][0]["cy_clean"])) >= 0.35 * real_sp
                ):
                    clusters_r[-1].append(a)
                else:
                    clusters_r.append([a])
            for cl_r in clusters_r:
                if len(cl_r) >= 2:
                    cl_r.sort(key=lambda x: -float(x["cy_clean"]))
                    cl_r[0]["chord"] = False
                    for extra_r in cl_r[1:]:
                        extra_r["chord"] = True
                else:
                    cl_r[0]["chord"] = False
                reord_c.extend(cl_r)
            cand_ancs = reord_c
            cand_note_n = sum(1 for a in cand_ancs if a.get("kind") == "note")
            if cand_note_n > best_bar_note_n:
                best_bar_note_n = cand_note_n
                best_bar_ancs = cand_ancs
            # Fast exit:
            # - On dense wide bars: if 15px native-res pass already confirmed no lost notes (<= orig) OR recovered >=6 notes, stop.
            # - On zero-miss bars: if we already recovered >=2 notes, stop.
            if is_dense_wide and (cand_note_n <= orig_note_n or best_bar_note_n >= orig_note_n + 6):
                break
            if is_zero_miss and best_bar_note_n >= 2:
                break

        min_gain = 2 if orig_note_n > 0 else 2
        if best_bar_ancs is not None and best_bar_note_n >= orig_note_n + min_gain:
            anchors_by_m[gm] = best_bar_ancs
            improved_any = True

    # Re-assign clean sequential anchor_ids across all measures if any bar changed
    if improved_any:
        aid = 1
        for mi in range(len(job.measure_boxes)):
            gm = job.global_m_start + mi
            for a in (anchors_by_m.get(gm) or []):
                a["anchor_id"] = aid
                aid += 1

    return improved_any


def _incremental_halfbar_rescan_dense_measures(
    job: Step4UnitJob,
    raw_im: Image.Image,
    staves_matched: list[dict[str, Any]],
    anchors_by_m: dict[int, list[dict[str, Any]]],
    det_counts_by_m: dict[int, dict[str, Any]],
    density_by_m: dict[int, dict[str, Any]],
    scale: float,
    model: Any,
    cop_pipe: Any,
    tmp_dir: Path,
) -> bool:
    """Zero-API-cost horizontal half-bar fine rescan for genuinely wide dense measures.
    Runs Copista's fast detector (`cop_pipe.inputs`) on overlapping Left/Right half-bar slices
    and merges ONLY newly discovered short curves and missed accidentals incrementally:
    - NEVER truncates or replaces existing full-bar long curves.
    - Flags full-bar vs half-bar accidental class disagreements as `accid_conflict` for micro-zoom.
    - Skips normal/sparse bars completely (0 ms overhead)."""
    if not job.measure_boxes or not staves_matched or job.is_unpitched or is_tab_pair_job(job):
        return False
    if str(job.staff_type or "").strip().lower() != "5-line":
        return False

    sps_valid = [float(sm.get("sp") or 0.0) for sm in staves_matched if float(sm.get("sp") or 0.0) >= 5.0]
    avg_sp = float(np.median(sps_valid)) if sps_valid else max(6.0, sum(st.sp for st in job.staves) / max(1, len(job.staves)))
    prior_by_local = {st.staff_local_idx: st for st in job.staves}
    clean_x0_page = float(job.clean_bbox_px[0])
    W, H = raw_im.size
    changed_any = False

    for mi, (mx0_p, mx1_p) in enumerate(job.measure_boxes):
        gm = job.global_m_start + mi
        d = density_by_m.get(gm) or {}
        ancs = anchors_by_m.get(gm) or []
        note_cnt = int(d.get("note_count") or sum(1 for a in ancs if a.get("kind") == "note"))
        sub32_cnt = int(d.get("sub32_count") or 0)
        acc_cnt = int(d.get("det_accid_count") or 0)
        bar_w_c = max(1.0, float(mx1_p) - float(mx0_p))
        bar_w_omr = bar_w_c * float(scale)

        # Strict dense-bar gate: only trigger when a single bar is both horizontally wide AND dense
        if bar_w_omr < 1450.0 or not (note_cnt >= 24 or sub32_cnt >= 8 or acc_cnt >= 10):
            continue

        bx0_c = max(0, int(math.floor(mx0_p - clean_x0_page)))
        bx1_c = min(W, int(math.ceil(mx1_p - clean_x0_page)))
        if bx1_c - bx0_c < int(round(12.0 * avg_sp)):
            continue

        mid_c = (bx0_c + bx1_c) // 2
        ov_c = max(int(round(3.5 * avg_sp)), int(round(0.06 * (bx1_c - bx0_c))))
        half_specs = [
            ("L", bx0_c, min(bx1_c, mid_c + ov_c), True, False),   # cut on right edge
            ("R", max(bx0_c, mid_c - ov_c), bx1_c, False, True),   # cut on left edge
        ]
        dc = det_counts_by_m.setdefault(
            gm,
            {
                "det_accid_count": 0,
                "det_dflat_count": 0,
                "det_dflat_suspect_count": 0,
                "det_dsharp_count": 0,
                "det_artic_count": 0,
                "det_artic_boxes": [],
                "det_accid_boxes": [],
                "det_curve_count": 0,
                "det_expr_count": 0,
                "det_tuplet_count": 0,
                "det_tuplet_hi_count": 0,
                "det_tuplet_types": [],
                "det_fermata_count": 0,
                "det_fermata_hi_count": 0,
                "det_meter_sigs": [],
                "det_mrest_count": 0,
                "det_ftrem_count": 0,
                "det_btrem_count": 0,
                "det_arpeg_count": 0,
                "det_hairpin_boxes": [],
                "det_dynamics": [],
                "det_curve_boxes": [],
            },
        )
        existing_curves = dc.setdefault("det_curve_boxes", [])
        existing_accids = dc.setdefault("det_accid_boxes", [])
        new_accids_for_bar: list[tuple[float, float, float, str, float]] = []

        for tag, sx0, sx1, cut_right, cut_left in half_specs:
            if sx1 - sx0 < int(round(5.0 * avg_sp)):
                continue
            crop = raw_im.crop((sx0, 0, sx1, H))
            cw = max(1, int(round(crop.width * scale)))
            ch = max(1, int(round(crop.height * scale)))
            crop_s = crop.resize((cw, ch), Image.Resampling.LANCZOS) if abs(scale - 1.0) > 1e-3 else crop
            px = 80
            py = max(110, int(round(ch * 0.25)))
            cv = Image.new("L", (cw + 2 * px, ch + 2 * py), 255)
            cv.paste(crop_s, (px, py))
            sp_path = tmp_dir / f"{job.unit_key}_hb_{gm}_{tag}.png"
            try:
                cv.save(sp_path)
                dets_h, _, _ = cop_pipe.inputs(sp_path, model)
            except Exception:
                continue
            finally:
                for _old in tmp_dir.glob(f"{sp_path.stem}.*"):
                    try:
                        _old.unlink(missing_ok=True)
                    except OSError:
                        pass

            for dh in (dets_h or []):
                cls_h = str(dh.get("cls") or "")
                conf_h = float(dh.get("conf") or dh.get("p") or 0.0)
                box_h = dh.get("xyxy") or [0, 0, 0, 0]
                if len(box_h) < 4:
                    continue
                x0_c = sx0 + (float(box_h[0]) - px) / scale
                y0_c = (float(box_h[1]) - py) / scale
                x1_c = sx0 + (float(box_h[2]) - px) / scale
                y1_c = (float(box_h[3]) - py) / scale
                cx_c = 0.5 * (x0_c + x1_c)
                cy_c = 0.5 * (y0_c + y1_c)

                # Reject symbols clipped against the artificial half-bar cut boundary
                if cut_right and x1_c >= sx1 - 1.2 * avg_sp:
                    continue
                if cut_left and x0_c <= sx0 + 1.2 * avg_sp:
                    continue

                if cls_h.startswith("curve") and conf_h >= 0.35 and (x1_c - x0_c) >= max(14.0, 1.5 * avg_sp):
                    ym_c = cy_c
                    is_dup_curve = any(
                        abs(float(ec.get("x0_clean") or 0.0) - x0_c) <= 2.2 * avg_sp
                        and abs(float(ec.get("x1_clean") or 0.0) - x1_c) <= 2.2 * avg_sp
                        and abs(0.5 * (float(ec.get("y0_clean") or 0.0) + float(ec.get("y1_clean") or 0.0)) - ym_c) <= 2.2 * avg_sp
                        for ec in existing_curves
                    )
                    if not is_dup_curve:
                        existing_curves.append({
                            "x0_clean": round(x0_c, 1),
                            "y0_clean": round(y0_c, 1),
                            "x1_clean": round(x1_c, 1),
                            "y1_clean": round(y1_c, 1),
                            "conf": round(conf_h, 3),
                            "source": "halfbar_rescan",
                        })
                        dc["det_curve_count"] = int(dc.get("det_curve_count") or 0) + 1
                        changed_any = True

                elif cls_h in _DECODE_ACCID_MAP and conf_h >= 0.45:
                    matched_old = None
                    for ea in existing_accids:
                        if (
                            abs(float(ea.get("cx_clean") or 0.0) - cx_c) <= 1.15 * avg_sp
                            and abs(float(ea.get("cy_clean") or 0.0) - cy_c) <= 0.95 * avg_sp
                        ):
                            matched_old = ea
                            break
                    if matched_old is not None:
                        old_cls = str(matched_old.get("cls") or "")
                        if old_cls and old_cls != cls_h and conf_h >= 0.55:
                            # Full-bar vs half-bar accidental disagreement -> flag nearest right-side notehead for micro-zoom!
                            cand_n = [
                                a for a in ancs
                                if a.get("kind") == "note"
                                and 0.15 * avg_sp <= (float(a.get("cx_clean") or 0.0) - cx_c) <= 4.5 * avg_sp
                                and abs(float(a.get("cy_clean") or 0.0) - cy_c) <= 0.75 * avg_sp
                            ]
                            if cand_n:
                                hit_a = min(cand_n, key=lambda a: abs(float(a.get("cy_clean") or 0.0) - cy_c) * 2.0 + (float(a.get("cx_clean") or 0.0) - cx_c))
                                hit_a["accid_conflict"] = f"fullbar_{old_cls[6:]}_vs_halfbar_{cls_h[6:]}"
                                changed_any = True
                    else:
                        # Dedup across L/R overlap zone
                        if not any(abs(na[0] - cx_c) <= 1.0 * avg_sp and abs(na[1] - cy_c) <= 0.85 * avg_sp for na in new_accids_for_bar):
                            new_accids_for_bar.append((cx_c, cy_c, x1_c, cls_h, conf_h))
                            existing_accids.append({
                                "cls": cls_h,
                                "cx_clean": round(cx_c, 1),
                                "cy_clean": round(cy_c, 1),
                                "x1_clean": round(x1_c, 1),
                                "conf": round(conf_h, 3),
                                "source": "halfbar_rescan",
                            })
                            dc["det_accid_count"] = int(dc.get("det_accid_count") or 0) + 1

        if new_accids_for_bar and ancs:
            n_upd = _apply_safe_decode_alters(
                ancs, new_accids_for_bar, prior_by_local, avg_sp, incremental_only=True
            )
            if n_upd > 0:
                # Re-run guarded in-measure carry-over for any notehead updated by newly discovered half-bar accidentals
                _ACC_D_SYM = {"natural": "", "sharp": "#", "flat": "b", "double-sharp": "##", "flat-flat": "bb"}
                active_k: dict[tuple[int, str, int], str] = {}
                for a in ancs:
                    if a.get("kind") != "note":
                        continue
                    mp = re.fullmatch(r"([A-G])([#b]*)(-?\d+)", str(a.get("pitch_draft") or ""))
                    if not mp:
                        continue
                    sk, _as, ok = mp.group(1), mp.group(2), int(mp.group(3))
                    stk = int(a.get("staff") or 1)
                    k3 = (stk, sk, ok)
                    ad = str(a.get("accidental_draft") or "").strip().lower()
                    if a.get("accid_rescan_added") and ad in _ACC_D_SYM and str(a.get("accid_conflict") or "") != "dense_chord_ambiguous":
                        active_k[k3] = _ACC_D_SYM[ad]
                    elif ad in _ACC_D_SYM:
                        active_k.pop(k3, None)
                    elif k3 in active_k:
                        a["pitch_draft"] = f"{sk}{active_k[k3]}{ok}"
                changed_any = True

    return changed_any


def _extract_1line_percussion_anchors(
    job: Step4UnitJob,
    dets: list[dict[str, Any]],
    scale: float,
    pad_x: int,
    pad_y: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract rhythm/position anchors for 1-line unpitched percussion from raw YOLOv7 detections."""
    clean_x0_page = float(job.clean_bbox_px[0])
    clean_y0_page = float(job.clean_bbox_px[1])
    st0 = job.staves[0] if job.staves else None
    staves_matched = [
        {
            "staff_local_idx": 1,
            "staff_id": st0.staff_id if st0 else 1,
            "copista_staff_idx": None,
            "y0_clean": round((st0.y0 - clean_y0_page) if st0 else 0.0, 2),
            "y1_clean": round((st0.y1 - clean_y0_page) if st0 else 0.0, 2),
            "sp": round(st0.sp if st0 else 10.0, 2),
            "prior_clef": "perc",
            "prior_fifths": 0,
            "detected_clef": "perc",
            "clef_events": [],
        }
    ]
    raw_anchors: list[dict[str, Any]] = []
    for d in dets:
        cls_name = str(d.get("cls") or "")
        conf = float(d.get("conf") or d.get("p") or 0.0)
        if conf < 0.25:
            continue
        suffix = cls_name.split("_", 1)[1] if "_" in cls_name else ""
        if cls_name.startswith(("note_", "notehead")):
            kind = "note"
            if suffix in DUR_ABBREV:
                ntype = suffix
            else:
                ntype = "half" if "half" in cls_name else ("whole" if "whole" in cls_name else "quarter")
        elif cls_name.startswith("rest_") or cls_name in ("mRest", "mRest_measure", "multiRest"):
            kind = "rest"
            if suffix in DUR_ABBREV:
                ntype = suffix
            else:
                ntype = "whole" if ("whole" in cls_name or "measure" in cls_name or "Rest" in cls_name) else (
                    "half" if "half" in cls_name else (
                        "eighth" if "8" in cls_name or "eighth" in cls_name else (
                            "16th" if "16" in cls_name else (
                                "32nd" if "32" in cls_name else "quarter"
                            )
                        )
                    )
                )
        else:
            continue
        box = d.get("xyxy") or [0, 0, 0, 0]
        cx_clean = (0.5 * (float(box[0]) + float(box[2])) - pad_x) / scale
        cy_clean = (0.5 * (float(box[1]) + float(box[3])) - pad_y) / scale
        x_page = cx_clean + clean_x0_page
        global_m, bar_in_sys = _map_x_to_measure(x_page, job.measure_boxes, job.global_m_start)

        attrs = d.get("attrs") if isinstance(d.get("attrs"), dict) else {}
        dots_raw = attrs.get("dots")
        dots = int(dots_raw) if isinstance(dots_raw, (int, float)) or (isinstance(dots_raw, str) and dots_raw.isdigit()) else 0
        stem_raw = attrs.get("stem")
        stem_v = stem_raw if stem_raw in ("up", "down") else None
        grace_raw = str(attrs.get("grace") or "")
        is_grace = grace_raw not in ("", "none", "<na>")

        raw_anchors.append({
            "global_m": global_m,
            "bar_in_system": bar_in_sys,
            "staff": 1,
            "voice": 1,
            "kind": kind,
            "cx_clean": round(cx_clean, 1),
            "cy_clean": round(cy_clean, 1),
            "staff_pos": 0,
            "pitch_draft": "B4" if kind == "note" else None,
            "accidental_draft": None,
            "type_draft": ntype,
            "dots": dots,
            "tuplet_draft": None,
            "chord": False,
            "grace": is_grace,
            "stem": stem_v,
            "ties_draft": [],
            "conf": round(conf, 3),
        })
    raw_anchors.sort(key=lambda a: (a["global_m"], a["cx_clean"], a["cy_clean"]))
    for aid, a in enumerate(raw_anchors, start=1):
        a["anchor_id"] = aid
    return staves_matched, raw_anchors




def _collect_det_symbol_counts(
    job: Step4UnitJob,
    dets: list[dict[str, Any]],
    scale: float,
    pad_x: int,
    pad_y: int = 0,
) -> dict[int, dict[str, Any]]:
    """Aggregate zero-cost Copista YOLOv7 non-note symbol detections per global measure."""
    clean_x0_page = float(job.clean_bbox_px[0])
    avg_sp = max(6.0, sum(st.sp for st in job.staves) / max(1, len(job.staves)))
    by_m: dict[int, dict[str, Any]] = {}
    flats_by_m: dict[int, list[tuple[float, float, float, float]]] = {}
    notes_by_m: dict[int, list[tuple[float, float]]] = {}
    for d in dets:
        conf = float(d.get("conf") or d.get("p") or 0.0)
        cls_name = str(d.get("cls") or "")
        fam = cls_name.split("_", 1)[0]
        if conf < (0.06 if fam == "hairpin" else 0.25):
            continue
        box = d.get("xyxy") or [0, 0, 0, 0]
        cx_clean = (0.5 * (float(box[0]) + float(box[2])) - pad_x) / scale
        cy_clean = (0.5 * (float(box[1]) + float(box[3])) - pad_y) / scale
        w_clean = (float(box[2]) - float(box[0])) / scale
        x_page = cx_clean + clean_x0_page
        gm, bis = _map_x_to_measure(x_page, job.measure_boxes, job.global_m_start)
        if cls_name.startswith("notehead"):
            notes_by_m.setdefault(gm, []).append((cx_clean, cy_clean))
        bucket = by_m.setdefault(
            gm,
            {
                "det_accid_count": 0,
                "det_dflat_count": 0,
                "det_dflat_suspect_count": 0,
                "det_dsharp_count": 0,
                "det_artic_count": 0,
                "det_artic_boxes": [],
                "det_accid_boxes": [],
                "det_curve_count": 0,
                "det_expr_count": 0,
                "det_tuplet_count": 0,
                "det_tuplet_hi_count": 0,
                "det_tuplet_types": [],
                "det_fermata_count": 0,
                "det_fermata_hi_count": 0,
                "det_meter_sigs": [],
                "det_mrest_count": 0,
                "det_ftrem_count": 0,
                "det_btrem_count": 0,
                "det_arpeg_count": 0,
                "det_hairpin_boxes": [],
                "det_dynamics": [],
                "det_curve_boxes": [],
            },
        )
        if fam == "hairpin":
            x0_c = (float(box[0]) - pad_x) / scale
            x1_c = (float(box[2]) - pad_x) / scale
            if (x1_c - x0_c) >= max(24.0, 2.8 * avg_sp):
                ht = "diminuendo" if any(k in cls_name.lower() for k in ("dim", "dec")) else "crescendo"
                bucket["det_hairpin_boxes"].append({
                    "type": ht,
                    "x0_clean": round(x0_c, 1),
                    "x1_clean": round(x1_c, 1),
                    "conf": round(conf, 3),
                })
            if conf >= 0.25:
                bucket["det_expr_count"] += 1
            continue
        if fam == "dynam":
            if conf >= 0.25:
                bucket["det_expr_count"] += 1
            if conf >= 0.22 and "_" in cls_name:
                d_val = cls_name.split("_", 1)[1].strip().lower()
                if d_val in ("ppp", "pp", "p", "mp", "mf", "f", "ff", "fff", "fp", "fz", "sf", "sfp", "sfz", "sffz", "rf", "rfz"):
                    bucket["det_dynamics"].append({
                        "value": d_val,
                        "cx_clean": round(cx_clean, 1),
                        "cy_clean": round(cy_clean, 1),
                        "conf": round(conf, 3),
                    })
            continue
        if fam == "accid" and cls_name != "accid_ks":
            bucket["det_accid_count"] += 1
            if cls_name in _DECODE_ACCID_MAP and conf >= 0.30:
                x1_c_acc = (float(box[2]) - pad_x) / scale
                bucket["det_accid_boxes"].append({
                    "cls": cls_name,
                    "cx_clean": round(cx_clean, 1),
                    "cy_clean": round(cy_clean, 1),
                    "x1_clean": round(x1_c_acc, 1),
                    "conf": round(conf, 3),
                })
            if cls_name == "accid_dflat" and conf >= 0.40:
                bucket["det_dflat_count"] += 1
            elif cls_name == "accid_dsharp" and conf >= 0.40:
                bucket["det_dsharp_count"] += 1
            elif cls_name == "accid_flat":
                flats_by_m.setdefault(gm, []).append((cx_clean, cy_clean, w_clean, conf))
                if conf >= 0.50 and w_clean >= 1.32 * avg_sp:
                    bucket["det_dflat_suspect_count"] += 1
        elif fam == "artic":
            bucket["det_artic_count"] += 1
            if conf >= 0.22:
                bucket["det_artic_boxes"].append({
                    "label": cls_name,
                    "cx_clean": round(cx_clean, 1),
                    "cy_clean": round(cy_clean, 1),
                    "conf": round(conf, 3),
                })
        elif fam == "curve":
            bucket["det_curve_count"] += 1
            x0_c = (float(box[0]) - pad_x) / scale
            y0_c = (float(box[1]) - pad_y) / scale
            x1_c = (float(box[2]) - pad_x) / scale
            y1_c = (float(box[3]) - pad_y) / scale
            if (x1_c - x0_c) >= max(14.0, 1.5 * avg_sp) and conf >= 0.25:
                bucket["det_curve_boxes"].append({
                    "x0_clean": round(x0_c, 1),
                    "y0_clean": round(y0_c, 1),
                    "x1_clean": round(x1_c, 1),
                    "y1_clean": round(y1_c, 1),
                    "conf": round(conf, 3),
                })
        elif fam in DENSE_MARK_FAMILIES:
            bucket["det_expr_count"] += 1
            if fam == "fTrem":
                bucket["det_ftrem_count"] += 1
            elif fam == "bTrem":
                bucket["det_btrem_count"] += 1
            elif fam == "arpeg" and conf >= 0.35:
                bucket["det_arpeg_count"] += 1
            elif fam == "fermata" and conf >= 0.35:
                bucket["det_fermata_count"] += 1
                if conf >= 0.80:
                    bucket["det_fermata_hi_count"] += 1
        elif fam in ("tuplet", "tupletBracket", "tupletNum"):
            bucket["det_tuplet_count"] += 1
            if conf >= 0.80 and fam in ("tuplet", "tupletNum"):
                bucket["det_tuplet_hi_count"] += 1
            if cls_name.startswith("tuplet_") and conf >= 0.40:
                t_num = cls_name[len("tuplet_"):].strip()
                if t_num.isdigit() and t_num not in bucket["det_tuplet_types"]:
                    bucket["det_tuplet_types"].append(t_num)
        elif fam == "meterSig" and conf >= 0.35:
            ms_val = _parse_copista_meter_cls(cls_name)
            if ms_val:
                mi = bis - 1
                if 0 <= mi < len(job.measure_boxes):
                    mx0, mx1 = job.measure_boxes[mi]
                    # Ignore cautionary meter reminders sitting at the far right edge of a bar
                    is_cautionary = (x_page > mx1 - 2.5 * avg_sp) and (x_page > mx0 + 6.0 * avg_sp)
                    is_in_opening = (bis == 1 and x_page <= mx0 + max(13.0 * avg_sp, 0.65 * (mx1 - mx0))) or (
                        bis > 1 and x_page <= mx0 + 6.5 * avg_sp
                    )
                    if is_in_opening and not is_cautionary:
                        bucket["det_meter_sigs"].append({"value": ms_val, "conf": round(conf, 3)})
        elif fam in ("mRest", "multiRest"):
            bucket["det_mrest_count"] += 1
    for gm_f, flist in flats_by_m.items():
        if len(flist) < 2:
            continue
        flist.sort(key=lambda t: t[0])
        npts = notes_by_m.get(gm_f) or []
        used_f: set[int] = set()
        for i_f in range(len(flist)):
            if i_f in used_f:
                continue
            cx1, cy1, _w1, cf1 = flist[i_f]
            for j_f in range(i_f + 1, len(flist)):
                if j_f in used_f:
                    continue
                cx2, cy2, _w2, cf2 = flist[j_f]
                dx_f = cx2 - cx1
                if dx_f > 1.55 * avg_sp:
                    break
                if dx_f >= 0.50 * avg_sp and abs(cy2 - cy1) <= 0.35 * avg_sp and max(cf1, cf2) >= 0.70 and min(cf1, cf2) >= 0.30:
                    mid_y = 0.5 * (cy1 + cy2)
                    if not any(cx1 < nx < cx2 and abs(ny - mid_y) <= 1.2 * avg_sp for nx, ny in npts):
                        used_f.add(i_f)
                        used_f.add(j_f)
                        by_m[gm_f]["det_dflat_count"] += 1
                        break
    for b in by_m.values():
        b["det_tuplet_types"] = sorted(b["det_tuplet_types"], key=lambda x: int(x) if x.isdigit() else 99)
        b["det_meter_sigs"].sort(key=lambda x: float(x.get("conf") or 0.0), reverse=True)
    return by_m


def _compute_measure_density_metrics(
    job: Step4UnitJob,
    staves_matched: list[dict[str, Any]],
    anchors_by_m: dict[int, list[dict[str, Any]]],
    det_counts_by_m: dict[int, dict[str, int]],
    raw_im: Image.Image | None,
) -> dict[int, dict[str, Any]]:
    """Compute objective per-measure information-density telemetry (zero API cost).
    Used to collect multi-genre calibration data before setting dense/simple API routing thresholds."""
    clean_x0_page = float(job.clean_bbox_px[0])
    avg_sp = sum(st.sp for st in job.staves) / max(1, len(job.staves))

    # Build staff-band vertical mask once for the unit image
    gray_arr: np.ndarray | None = None
    staff_mask: np.ndarray | None = None
    if raw_im is not None:
        gray_arr = np.asarray(raw_im, dtype=np.uint8)
        h_im = gray_arr.shape[0]
        staff_mask = np.zeros(h_im, dtype=bool)
        for sm in staves_matched:
            sp_s = float(sm.get("sp") or avg_sp or 10.0)
            y0_s = max(0, int(round(float(sm.get("y0_clean") or 0.0) - 0.5 * sp_s)))
            y1_s = min(h_im, int(round(float(sm.get("y1_clean") or 0.0) + 0.5 * sp_s)) + 1)
            if y1_s > y0_s:
                staff_mask[y0_s:y1_s] = True

    mid_clef_by_m: dict[int, int] = {}
    for sm in staves_matched:
        for ce in sm.get("clef_events") or []:
            if not ce.get("is_bar_start"):
                gm_c = int(ce.get("global_m") or 0)
                mid_clef_by_m[gm_c] = mid_clef_by_m.get(gm_c, 0) + 1

    out: dict[int, dict[str, Any]] = {}
    for mi, (mx0, mx1) in enumerate(job.measure_boxes):
        gm = job.global_m_start + mi
        ancs = anchors_by_m.get(gm) or []
        notes = [a for a in ancs if a.get("kind") == "note"]
        rests = [a for a in ancs if a.get("kind") == "rest"]
        note_count = len(notes)
        rest_count = len(rests)
        chord_note_count = sum(1 for a in notes if a.get("chord"))
        grace_count = sum(1 for a in notes if a.get("grace"))
        onset_count = sum(1 for a in notes if not a.get("chord") and not a.get("grace"))
        sub16_count = sum(1 for a in notes if str(a.get("type_draft") or "") in SUB16_TYPES)
        sub32_count = sum(1 for a in notes if str(a.get("type_draft") or "") in SUB32_TYPES)
        tuplet_note_count = sum(1 for a in notes if a.get("tuplet_draft"))
        anchor_accid_count = sum(1 for a in notes if a.get("accidental_draft"))
        low_conf_note_count = sum(1 for a in notes if float(a.get("conf") or 0.0) < 0.70)
        voice_count = len({int(a.get("voice") or 1) for a in notes})
        active_staff_count = len({int(a.get("staff") or 1) for a in notes})

        dc = det_counts_by_m.get(gm) or {}
        det_accid = int(dc.get("det_accid_count", 0))
        det_dflat = int(dc.get("det_dflat_count", 0))
        det_dflat_suspect = int(dc.get("det_dflat_suspect_count", 0))
        det_dsharp = int(dc.get("det_dsharp_count", 0))
        det_artic = int(dc.get("det_artic_count", 0))
        det_curve = int(dc.get("det_curve_count", 0))
        det_expr = int(dc.get("det_expr_count", 0))
        det_tuplet = int(dc.get("det_tuplet_count", 0))
        det_tuplet_hi = int(dc.get("det_tuplet_hi_count", 0))
        det_tuplet_types = list(dc.get("det_tuplet_types") or [])
        det_fermata = int(dc.get("det_fermata_count", 0))
        det_fermata_hi = int(dc.get("det_fermata_hi_count", 0))
        det_meter_sigs = list(dc.get("det_meter_sigs") or [])
        det_mrest = int(dc.get("det_mrest_count", 0))
        det_ftrem = int(dc.get("det_ftrem_count", 0))
        det_btrem = int(dc.get("det_btrem_count", 0))
        det_arpeg = int(dc.get("det_arpeg_count", 0))
        mid_clef = mid_clef_by_m.get(gm, 0)

        # Count Step 3 corridor doubts overlapping this measure box
        doubt_cnt = 0
        for db in job.doubts:
            bbox = db.get("bbox_px") or db.get("bbox")
            if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
                dx0, dx1 = float(bbox[0]), float(bbox[2])
                if dx1 >= mx0 and dx0 <= mx1:
                    doubt_cnt += 1

        width_sp = round(max(0.0, (mx1 - mx0) / max(1.0, avg_sp)), 2)
        notes_per_10sp = round(note_count / max(0.5, width_sp / 10.0), 2)

        ink_total = 0.0
        ink_staff = 0.0
        ink_corridor = 0.0
        if gray_arr is not None:
            w_im = gray_arr.shape[1]
            # Exclude 2px barline edges so bare barlines don't inflate empty measures
            x0_i = max(0, min(w_im, int(round(mx0 - clean_x0_page)) + 2))
            x1_i = max(x0_i, min(w_im, int(round(mx1 - clean_x0_page)) - 2))
            if x1_i > x0_i:
                sl = gray_arr[:, x0_i:x1_i]
                dark = sl < 180
                ink_total = round(float(dark.mean()), 4)
                if staff_mask is not None and staff_mask.any():
                    ink_staff = round(float(dark[staff_mask, :].mean()), 4)
                    corr_mask = ~staff_mask
                    if corr_mask.any():
                        ink_corridor = round(float(dark[corr_mask, :].mean()), 4)

        total_extra_marks = (
            det_artic
            + det_expr
            + det_curve
            + det_tuplet
            + max(anchor_accid_count, det_accid)
            + mid_clef
        )
        is_empty_or_rest_est = bool(
            note_count == 0
            and (det_mrest > 0 or rest_count > 0 or job.all_rest or ink_corridor < 0.015)
        )

        out[gm] = {
            "density_version": DENSITY_VERSION,
            "note_count": note_count,
            "rest_count": rest_count,
            "onset_count": onset_count,
            "chord_note_count": chord_note_count,
            "chord_ratio": round(chord_note_count / note_count, 3) if note_count else 0.0,
            "sub16_count": sub16_count,
            "sub32_count": sub32_count,
            "sub16_ratio": round(sub16_count / note_count, 3) if note_count else 0.0,
            "grace_count": grace_count,
            "tuplet_note_count": tuplet_note_count,
            "anchor_accid_count": anchor_accid_count,
            "det_accid_count": det_accid,
            "det_dflat_count": det_dflat,
            "det_dflat_suspect_count": det_dflat_suspect,
            "det_dsharp_count": det_dsharp,
            "det_artic_count": det_artic,
            "det_artic_boxes": sorted(list(dc.get("det_artic_boxes") or []), key=lambda x: float(x.get("cx_clean") or 0.0)),
            "det_curve_count": det_curve,
            "det_expr_count": det_expr,
            "det_tuplet_count": det_tuplet,
            "det_tuplet_hi_count": det_tuplet_hi,
            "det_tuplet_types": det_tuplet_types,
            "det_fermata_count": det_fermata,
            "det_fermata_hi_count": det_fermata_hi,
            "det_meter_sigs": det_meter_sigs,
            "det_mrest_count": det_mrest,
            "det_ftrem_count": det_ftrem,
            "det_btrem_count": det_btrem,
            "det_arpeg_count": det_arpeg,
            "det_hairpin_boxes": list(dc.get("det_hairpin_boxes") or []),
            "det_dynamics": sorted(list(dc.get("det_dynamics") or []), key=lambda x: float(x.get("cx_clean") or 0.0)),
            "det_curve_boxes": sorted(list(dc.get("det_curve_boxes") or []), key=lambda x: float(x.get("x0_clean") or 0.0)),
            "mid_bar_clef_count": mid_clef,
            "total_extra_marks": total_extra_marks,
            "voice_count": voice_count,
            "active_staff_count": active_staff_count,
            "low_conf_note_count": low_conf_note_count,
            "step3_doubt_count": doubt_cnt,
            "width_sp": width_sp,
            "notes_per_10sp": notes_per_10sp,
            "ink_ratio_total": ink_total,
            "ink_ratio_staff": ink_staff,
            "ink_ratio_corridor": ink_corridor,
            "n_staves": job.n_staves,
            "is_grand": job.is_grand,
            "is_unpitched": job.is_unpitched,
            "step2_all_rest": job.all_rest,
            "is_empty_or_rest_est": is_empty_or_rest_est,
        }
    return out


def _aggregate_window_density(
    measures_in_win: list[dict[str, Any]],
    density_by_m: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    """Summarize measure density metrics across a reading window."""
    ms = [density_by_m[int(m["global_m"])] for m in measures_in_win if int(m["global_m"]) in density_by_m]
    if not ms:
        return {
            "density_version": DENSITY_VERSION,
            "measure_count": len(measures_in_win),
            "note_count": 0,
            "chord_note_count": 0,
            "sub16_count": 0,
            "sub32_count": 0,
            "total_extra_marks": 0,
            "max_notes_per_bar": 0,
            "max_voice_count": 0,
            "max_ink_ratio_corridor": 0.0,
            "all_empty_or_rest": True,
        }
    return {
        "density_version": DENSITY_VERSION,
        "measure_count": len(ms),
        "note_count": sum(d["note_count"] for d in ms),
        "chord_note_count": sum(d["chord_note_count"] for d in ms),
        "sub16_count": sum(d["sub16_count"] for d in ms),
        "sub32_count": sum(d["sub32_count"] for d in ms),
        "total_extra_marks": sum(d["total_extra_marks"] for d in ms),
        "max_notes_per_bar": max(d["note_count"] for d in ms),
        "max_voice_count": max(d["voice_count"] for d in ms),
        "max_ink_ratio_corridor": round(max(d["ink_ratio_corridor"] for d in ms), 4),
        "all_empty_or_rest": all(d["is_empty_or_rest_est"] for d in ms),
    }


VOCAL_KEYWORDS: tuple[str, ...] = (
    "voice",
    "vocal",
    "voix",
    "voci",
    "voce",
    "soprano",
    "sopran",
    "soprani",
    "sopranos",
    "mezzo",
    "contralto",
    "contralti",
    "alto voice",
    "tenor",
    "tenori",
    "tenors",
    "baritone",
    "bariton",
    "bass voice",
    "chorus",
    "choir",
    "choeur",
    "coro",
    "chor",
    "chant",
    "canto",
    "gesang",
    "stimme",
    "singstimme",
    "sprecher",
    "narrator",
    "reciter",
    "soloist",
    "singer",
    "人声",
    "声乐",
    "女高音",
    "女中音",
    "女低音",
    "男高音",
    "男中音",
    "男低音",
    "合唱",
    "独唱",
    "领唱",
    "童声",
    "混声",
    "男声",
    "女声",
)

_NON_VOCAL_EXCLUSIONS: tuple[str, ...] = (
    "viola",
    "viol",
    "violin",
    "cello",
    "contrabass",
    "double bass",
    "string bass",
    "strings",
    "sax",
    "flute",
    "clarinet",
    "oboe",
    "bassoon",
    "recorder",
    "cornet",
    "trumpet",
    "horn",
    "trombone",
    "tuba",
    "euphonium",
    "drum",
    "guitar",
    "clef",
    "中提琴",
    "低音提琴",
    "大提琴",
    "小提琴",
    "弦乐",
    "萨克斯",
    "长笛",
    "单簧管",
    "双簧管",
    "巴松",
    "大管",
    "小号",
    "圆号",
    "长号",
    "大号",
    "次中音号",
    "上低音号",
    "鼓",
)

PERCUSSION_KEYWORDS: tuple[str, ...] = (
    "percussion",
    "drum",
    "snare",
    "cymbal",
    "hi-hat",
    "hihat",
    "triangle",
    "tam-tam",
    "tamtam",
    "gong",
    "tambourine",
    "woodblock",
    "wood block",
    "claves",
    "castanet",
    "cowbell",
    "tom-tom",
    "tomtom",
    "timbale",
    "bongo",
    "conga",
    "maraca",
    "shaker",
    "cabasa",
    "guiro",
    "whip",
    "slapstick",
    "ratchet",
    "sleigh",
    "anvil",
    "brake drum",
    "打击乐",
    "军鼓",
    "小鼓",
    "大鼓",
    "底鼓",
    "爵士鼓",
    "架子鼓",
    "镲",
    "吊镲",
    "踩镲",
    "三角铁",
    "锣",
    "木鱼",
    "响板",
    "铃鼓",
    "牛铃",
    "沙锤",
    "邦戈",
    "康加",
)


def is_vocal_job(job: Step4UnitJob) -> bool:
    """Detect vocal/choral staves that may carry multi-language lyrics below/above the staff.
    Resolves canonical_instrument via music_instruments FIRST so French 'Altos' (Viola) / 'Basses'
    (Double Bass) / 'Soprano/Alto/Tenor/Baritone Saxophone' / 'Tenor Trombone' are NEVER misclassified."""
    canon = str(job.canonical_instrument or "").strip()
    if canon:
        try:
            from app.music_instruments import resolve_instrument
            ent = resolve_instrument(canon)
            if ent is not None:
                return ent.family == "vocal"
        except Exception:
            pass
    probe = f"{canon} {job.label_zh or ''}".lower()
    if any(ex in probe for ex in _NON_VOCAL_EXCLUSIONS):
        return False
    return any(k in probe for k in VOCAL_KEYWORDS)


def is_percussion_job(job: Step4UnitJob) -> bool:
    """Detect unpitched or multi-percussion staves that may carry special notehead shapes (x, circle-x, diamond, triangle, slash)."""
    if job.is_unpitched or str(job.staff_type or "").lower() in ("1-line", "drum-kit"):
        return True
    probe = f"{job.canonical_instrument or ''} {job.label_zh or ''}".lower()
    if any(k in probe for k in PERCUSSION_KEYWORDS):
        return True
    if any(str(st.clef or "").lower() in ("perc", "percussion") for st in (job.staves or [])):
        return True
    return False


def is_drum_kit_job(job: Step4UnitJob) -> bool:
    """Detect 5-line Drum Kit staves where Copista-28m pitch reading must be bypassed."""
    if str(job.staff_type or "").strip().lower() == "drum-kit":
        return True
    probe = f"{job.canonical_instrument or ''} {job.label_zh or ''}".lower()
    if any(k in probe for k in ("drum kit", "drum set", "drumset", "drums", "架子鼓", "爵士鼓")):
        if any(int(getattr(st, "staff_lines", 5) or 5) >= 5 for st in (job.staves or [])):
            return True
    return False


def is_tab_only_job(job: Step4UnitJob) -> bool:
    """Detect pure TAB staves (all staves are TAB) where Copista-28m must be bypassed."""
    if str(job.staff_type or "").strip().lower() == "tab":
        return True
    if job.staves and all(str(st.clef or "").strip().upper() == "TAB" for st in job.staves):
        return True
    return False


def is_tab_pair_job(job: Step4UnitJob) -> bool:
    """Detect 5-line + TAB paired units (e.g., Guitar/Bass notation + TAB)."""
    if bool(getattr(job, "is_tab_pair", False)):
        return True
    if job.n_staves >= 2 and job.staves:
        has_tab = any(str(st.clef or "").strip().upper() == "TAB" for st in job.staves)
        has_non_tab = any(str(st.clef or "").strip().upper() != "TAB" for st in job.staves)
        return has_tab and has_non_tab
    return False


def _has_tremolo_ostinato_pattern(measures: list[dict[str, Any]]) -> bool:
    """Detect measured tremolo / alternating-pitch ostinato bars (e.g. Harp/Timpani/Strings repeating 1-2 pitches >=4x)."""
    for m in measures:
        ancs = [a for a in (m.get("anchors") or []) if a.get("kind") == "note" and a.get("pitch_draft")]
        if len(ancs) >= 4:
            uniq_p = {str(a.get("pitch_draft") or "").strip().upper() for a in ancs}
            if len(uniq_p) <= 2:
                return True
    return False


def classify_unit_density_tier(
    job: Step4UnitJob,
    density_by_m: dict[int, dict[str, Any]],
    *,
    relaxed: bool = False,
) -> tuple[str, str]:
    """Classify a system-unit strip into 3 routing tiers ('skip' / 'simple' / 'dense') using zero-cost 4a telemetry.
    - high (relaxed=False): conservative gate (0 32nd+, max_n<=12, max_s16<=4, max_acc<=3, max_mk<=10).
    - low  (relaxed=True):  calibrated true-density gate — keeps multi-staff, unpitched percussion, ANY 32nd+ note,
      ANY grace note, dense accidentals (max_acc>=4), polyphony/chords (max_v>=2 or max_ch>=4), dense runs
      (max_n>=16 or max_s16>=8), and dense mark-heavy passages (max_mk>=12 with max_n>=8) in 'dense'; only relaxes
      clean light-16th (max_s16 5..7, max_acc<=3) and sparse expressive-mark bars into 'simple'."""
    ms = list(density_by_m.values())
    if not ms:
        if job.all_rest and job.unit_trust != "weak":
            return "skip", "no_measures_all_rest"
        return "dense", "no_density_telemetry"

    tot_n = sum(int(d.get("note_count") or 0) for d in ms)
    tot_s32 = sum(int(d.get("sub32_count") or 0) for d in ms)
    tot_gr = sum(int(d.get("grace_count") or 0) for d in ms)
    max_n = max(int(d.get("note_count") or 0) for d in ms)
    max_s16 = max(int(d.get("sub16_count") or 0) for d in ms)
    max_ch = max(int(d.get("chord_note_count") or 0) for d in ms)
    max_v = max(int(d.get("voice_count") or 0) for d in ms)
    max_acc = max(max(int(d.get("anchor_accid_count") or 0), int(d.get("det_accid_count") or 0)) for d in ms)
    max_mk = max(int(d.get("total_extra_marks") or 0) for d in ms)
    max_ic = max(float(d.get("ink_ratio_corridor") or 0.0) for d in ms)

    vocal = is_vocal_job(job)
    perc = is_percussion_job(job)
    drum_kit = is_drum_kit_job(job)
    tab_only = is_tab_only_job(job)
    tab_pair = is_tab_pair_job(job)
    if drum_kit or tab_only or tab_pair:
        is_band_top_staff = bool(getattr(job, "band_extension", False)) and int(job.unit_idx) == 1
        all_emp_4a = all(bool(d.get("is_empty_or_rest_est")) for d in ms)
        if tot_n == 0 and max_mk == 0 and job.unit_trust != "weak" and not is_band_top_staff:
            if (job.all_rest and max_ic < 0.015) or (all_emp_4a and max_ic < 0.045):
                return "skip", f"band_special_all_rest, all_emp={all_emp_4a}, max_ink_corridor={max_ic:.3f}"
        if drum_kit:
            return "dense", "drum_kit_vlm_direct"
        if tab_only:
            return "dense", "tab_vlm_direct"
        return "dense", "tab_pair_joint_vlm"
    if perc:
        # Copista-28m can miss unusual percussion noteheads (x/circle-x/triangle/diamond/slash),
        # so only skip a percussion strip when Step 3 ALSO confirmed all-rest AND corridor ink is near zero!
        if tot_n == 0 and max_mk == 0 and job.all_rest and max_ic < 0.015:
            return "skip", f"percussion_all_rest, max_ink_corridor={max_ic:.3f}<0.015"
    else:
        skip_ink_lim = 0.004 if (bool(getattr(job, "band_extension", False)) and int(job.unit_idx) == 1) else (0.020 if vocal else 0.035)
        if tot_n == 0 and max_mk == 0 and max_ic < skip_ink_lim:
            return "skip", f"tot_n=0, max_mk=0, max_ink_corridor={max_ic:.3f}<{skip_ink_lim:.3f}"

    reasons: list[str] = []
    if job.n_staves > 1 or job.is_grand:
        reasons.append(f"n_staves={job.n_staves}")
    if job.is_unpitched or str(job.staff_type or "").lower() == "1-line":
        reasons.append("unpitched_percussion_noteheads")

    if relaxed:
        # Strictly a subset of 'high' dense: never stricter than 'high', only relaxes light-16th (5..7),
        # moderate note counts (13..15), and sparse expressive-mark bars while keeping 32nd notes & max_acc>=4 in dense.
        if tot_s32 > 0:
            reasons.append(f"sub32={tot_s32}")
        if max_n >= 16:
            reasons.append(f"max_n={max_n}>=16")
        if max_s16 >= 8:
            reasons.append(f"max_s16={max_s16}>=8")
        if max_acc >= 4:
            reasons.append(f"max_acc={max_acc}>=4")
        if max_mk >= 12 and max_n >= 8:
            reasons.append(f"max_mk={max_mk}>=12&max_n={max_n}>=8")
    else:
        if tot_s32 > 0:
            reasons.append(f"sub32={tot_s32}")
        if max_n > 12:
            reasons.append(f"max_n={max_n}>12")
        if max_s16 > 4:
            reasons.append(f"max_s16={max_s16}>4")
        if max_acc > 3:
            reasons.append(f"max_acc={max_acc}>3")
        if max_mk > 10:
            reasons.append(f"max_mk={max_mk}>10")

    if not reasons:
        return (
            "simple",
            f"1-staff, tot_n={tot_n}, max_n={max_n}, max_s16={max_s16}, max_acc={max_acc}, max_mk={max_mk}",
        )
    return "dense", ", ".join(reasons)


def plan_low_multi_strip_batches(
    jobs: list[Step4UnitJob],
    s4a_by_unit: dict[str, dict[str, Any]],
    *,
    eco_local_fastpath: bool = True,
    max_batch_units: int = 3,
    max_batch_notes: int = 45,
    max_batch_height_px: int = 1400,
) -> tuple[list[list[Step4UnitJob]], set[str]]:
    """Group eligible 'low'-tier PURE MONOPHONIC simple single-staff single-window strips on the same
    (page_no, system_idx) into vertical multi-strip batches (size 2..max_batch_units).
    Excludes chords, polyphony, grace notes, tremolos/ostinatos, heavy marks, and dense vocal lines so
    multi-strip accuracy stays near 100%."""
    eligible_by_sys: dict[tuple[int, int], list[tuple[Step4UnitJob, int, int]]] = {}

    for j in jobs:
        if (
            j.n_staves != 1
            or j.is_grand
            or j.is_unpitched
            or is_percussion_job(j)
            or is_drum_kit_job(j)
            or is_tab_only_job(j)
            or is_tab_pair_job(j)
        ):
            continue
        u4a = s4a_by_unit.get(j.unit_key) or {}
        ms = list(u4a.get("measures") or [])
        density_by_m = {int(m.get("global_m") or idx): (m.get("density") or {}) for idx, m in enumerate(ms, start=1)}
        low_tier, _ = classify_unit_density_tier(j, density_by_m, relaxed=True)
        if low_tier != "simple":
            continue
        if eco_local_fastpath:
            is_loc = bool(u4a.get("eco_local_eligible")) if "eco_local_eligible" in u4a else check_strict_local_fastpath(j, ms)
            if is_loc:
                continue
        rw_list = list(u4a.get("reading_windows") or [])
        n_wins = len(rw_list) if rw_list else max(1, len(j.windows))
        if n_wins != 1:
            continue

        # Strict monophonic + no-tremolo + no-grace + low-mark safety gates for vertical batching
        ds = [m.get("density") or {} for m in ms]
        tot_ch = sum(int(d.get("chord_note_count") or 0) for d in ds)
        max_v = max((int(d.get("voice_count") or 0) for d in ds), default=0)
        tot_gr = sum(int(d.get("grace_count") or 0) for d in ds)
        max_mk = max((int(d.get("total_extra_marks") or 0) for d in ds), default=0)
        if tot_ch > 0 or max_v > 1 or tot_gr > 0 or max_mk > 8:
            continue
        if _has_tremolo_ostinato_pattern(ms):
            continue

        # Exclude dense vocal strips from batching to keep lyric alignment clean
        if is_vocal_job(j):
            max_ic = max((float(d.get("ink_ratio_corridor") or 0.0) for d in ds), default=0.0)
            tot_nv = sum(int(d.get("note_count") or 0) for d in ds)
            if max_ic >= 0.14 or tot_nv > 24:
                continue

        tot_n = sum(int(d.get("note_count") or 0) for d in ds)
        est_h = 280
        if rw_list and rw_list[0].get("zoom_height"):
            est_h = int(rw_list[0]["zoom_height"])
        elif j.clean_bbox_px and len(j.clean_bbox_px) == 4:
            est_h = max(160, int(round((j.clean_bbox_px[3] - j.clean_bbox_px[1]) * 1.4)))

        eligible_by_sys.setdefault((j.page_no, j.system_idx), []).append((j, tot_n, est_h))

    batches: list[list[Step4UnitJob]] = []
    batched_keys: set[str] = set()
    header_px = 34

    for sys_key in sorted(eligible_by_sys.keys()):
        items = sorted(eligible_by_sys[sys_key], key=lambda x: x[0].unit_idx)
        cur_jobs: list[Step4UnitJob] = []
        cur_notes = 0
        cur_h = 0
        for j, tn, eh in items:
            if cur_jobs and (
                len(cur_jobs) >= max_batch_units
                or (cur_notes + tn > max_batch_notes)
                or (cur_h + eh + header_px > max_batch_height_px)
            ):
                if len(cur_jobs) >= 2:
                    batches.append(cur_jobs)
                    for bj in cur_jobs:
                        batched_keys.add(bj.unit_key)
                cur_jobs = []
                cur_notes = 0
                cur_h = 0
            cur_jobs.append(j)
            cur_notes += tn
            cur_h += eh + header_px
        if len(cur_jobs) >= 2:
            batches.append(cur_jobs)
            for bj in cur_jobs:
                batched_keys.add(bj.unit_key)

    return batches, batched_keys


def check_strict_local_fastpath(
    job: Step4UnitJob,
    measures_out: list[dict[str, Any]],
) -> bool:
    """Strict 6-gate check for 'eco' draft preset pure-local Copista fast-path (0 API calls).
    Requires 1-staff non-vocal pitched strip, 0 chords, single voice, 0 low-conf notes,
    no extreme ledger lines, sparse marks, and 100% local beat conservation across every bar."""
    from fractions import Fraction

    if (
        job.n_staves != 1
        or job.is_grand
        or job.is_unpitched
        or is_vocal_job(job)
        or is_percussion_job(job)
        or is_drum_kit_job(job)
        or is_tab_only_job(job)
        or is_tab_pair_job(job)
        or (bool(getattr(job, "band_extension", False)) and int(job.unit_idx) == 1)
        or not measures_out
    ):
        return False

    ds = [m.get("density") or {} for m in measures_out]
    if any(not d for d in ds):
        return False

    if not all(int(d.get("chord_note_count") or 0) == 0 and int(d.get("voice_count") or 0) <= 1 for d in ds):
        return False
    if not all(
        int(d.get("sub32_count") or 0) == 0
        and int(d.get("tuplet_note_count") or 0) == 0
        and int(d.get("det_tuplet_count") or 0) == 0
        and int(d.get("sub16_count") or 0) <= 2
        and int(d.get("mid_bar_clef_count") or 0) == 0
        and int(d.get("low_conf_note_count") or 0) == 0
        and max(int(d.get("anchor_accid_count") or 0), int(d.get("det_accid_count") or 0)) <= 1
        and int(d.get("det_curve_count") or 0) <= 2
        and int(d.get("det_expr_count") or 0) <= 2
        and int(d.get("det_ftrem_count") or 0) == 0
        and int(d.get("det_btrem_count") or 0) == 0
        and int(d.get("total_extra_marks") or 0) <= 6
        for d in ds
    ):
        return False

    all_notes = [a for m in measures_out for a in (m.get("anchors") or []) if a.get("kind") == "note"]
    if not all_notes:
        return False
    if not all(-3 <= int(a.get("staff_pos") or 0) <= 11 for a in all_notes):
        return False

    ts_val = None
    for tsp in job.time_signatures_prior:
        if isinstance(tsp, dict) and int(tsp.get("bar_in_system") or 0) == 1 and tsp.get("value"):
            ts_val = str(tsp["value"])
            break
        if isinstance(tsp, str) and tsp:
            ts_val = tsp
            break
    ts_p = parse_time_sig(ts_val) if ts_val else None
    if ts_p is None:
        return False

    exp_q = ts_p[2]
    for m in measures_out:
        ancs = m.get("anchors") or []
        if not ancs:
            continue
        q_sum = Fraction(0)
        for a in ancs:
            if a.get("chord") or a.get("grace"):
                continue
            ev: dict[str, Any] = {
                "kind": a["kind"],
                "type": a.get("type_draft") or "quarter",
                "dots": int(a.get("dots") or 0),
            }
            if a.get("tuplet_draft"):
                ev["tuplet"] = a["tuplet_draft"]
            q_sum += event_quarters(ev)
        if q_sum != exp_q:
            return False
    return True


def _plan_density_windows(
    job: Step4UnitJob,
    anchors_by_m: dict[int, list[dict[str, Any]]],
    *,
    max_strip_notes: int = 65,
    min_whole_scale: float = 1.25,
    target_max_width: float = 2600.0,
) -> list[tuple[int, int]]:
    """Plan Whole-Strip-First reading windows (0-based bar indices [s_i, e_i] inclusive).
    Packs the ENTIRE strip into 1 window whenever total notes <= max_strip_notes AND whole-strip zoom
    stays >= min_whole_scale (validated by Ablation A4: -40% cost, -73% calls, avoids barline clipping).
    Only splits ultra-dense strips (e.g. Ravel 80+ notes/strip) or ultra-wide strips into balanced sub-windows."""
    n_m = len(job.measure_boxes)
    if n_m <= 0:
        return []

    note_counts = [
        sum(1 for a in (anchors_by_m.get(job.global_m_start + i) or []) if a.get("kind") == "note")
        for i in range(n_m)
    ]
    tot_notes = sum(note_counts)
    avg_sp = sum(st.sp for st in job.staves) / max(1, len(job.staves))
    span_w = max(1.0, float(job.measure_boxes[-1][1] - job.measure_boxes[0][0]) + 4.6 * avg_sp)
    whole_scale = target_max_width / span_w

    if tot_notes <= max_strip_notes and whole_scale >= min_whole_scale:
        return [(0, n_m - 1)]

    # Ultra-dense or ultra-wide strip: pack contiguous bars within both note budget and min zoom scale
    wins: list[tuple[int, int]] = []
    i = 0
    while i < n_m:
        if note_counts[i] >= 28:
            wins.append((i, i))
            i += 1
            continue
        j = i
        tot = note_counts[i]
        while (j + 1) < n_m:
            if note_counts[j + 1] >= 28:
                break
            if tot + note_counts[j + 1] > max_strip_notes:
                break
            sub_w = float(job.measure_boxes[j + 1][1] - job.measure_boxes[i][0]) + 4.6 * avg_sp
            if (target_max_width / max(1.0, sub_w)) < min_whole_scale:
                break
            j += 1
            tot += note_counts[j]
        wins.append((i, j))
        i = j + 1
    return wins


def _draw_five_color_guides(
    draw: ImageDraw.ImageDraw,
    staves_matched: list[dict[str, Any]],
    x_start: int,
    x_end: int,
    y_offset: int,
    scale: float,
    is_unpitched: bool,
    *,
    clean_x_start: float | None = None,
    clean_x_end: float | None = None,
) -> None:
    """Overlay crisp 1px color-coded staff-line guides (5-line standard/drum-kit, 6-line/4-line TAB)."""
    ext_colors = list(FIVE_LINE_COLORS) + [(6, 182, 212)]  # 6th string cyan for 6-line TAB
    for sm in staves_matched:
        n_lines = int(sm.get("staff_lines") or (1 if is_unpitched else 5))
        if n_lines <= 1:
            continue
        y0 = float(sm.get("y0_clean") or 0.0)
        y1 = float(sm.get("y1_clean") or 0.0)
        if y1 <= y0 + 4.0:
            continue
        step = (y1 - y0) / float(max(1, n_lines - 1))
        use_tilt = (
            bool(sm.get("use_local_tilt"))
            and sm.get("y0_slope") is not None
            and sm.get("y0_intercept") is not None
            and clean_x_start is not None
            and clean_x_end is not None
        )
        if use_tilt:
            slp = float(sm["y0_slope"])
            icp = float(sm["y0_intercept"])
            y0_l = slp * float(clean_x_start) + icp
            y0_r = slp * float(clean_x_end) + icp
            for line_idx in range(n_lines):
                col = ext_colors[line_idx % len(ext_colors)]
                yy_l = int(round((y0_l + line_idx * step) * scale)) + y_offset
                yy_r = int(round((y0_r + line_idx * step) * scale)) + y_offset
                draw.line([(x_start, yy_l), (x_end, yy_r)], fill=col, width=1)
        else:
            for line_idx in range(n_lines):
                col = ext_colors[line_idx % len(ext_colors)]
                yy = int(round((y0 + line_idx * step) * scale)) + y_offset
                draw.line([(x_start, yy), (x_end, yy)], fill=col, width=1)


def _render_zoomed_reading_windows(
    job: Step4UnitJob,
    staves_matched: list[dict[str, Any]],
    anchors_by_m: dict[int, list[dict[str, Any]]],
    zoom_clean_dir: Path,
    anchored_dir: Path,
    *,
    win_ranges_override: list[tuple[int, int]] | None = None,
    hide_anchor_boxes: bool = False,
) -> list[dict[str, Any]]:
    """Render Old-Skill high-zoom (3x-4x) Clean Window (Image 1, NO orange lines over staff!)
    + 5-color Staff-Guide & #id:pitch/dur Anchor Overlay (Image 2) for each density-adapted window."""
    zoom_clean_dir.mkdir(parents=True, exist_ok=True)
    anchored_dir.mkdir(parents=True, exist_ok=True)

    clean_im = Image.open(job.clean_path).convert("RGB")
    clean_x0_page = float(job.clean_bbox_px[0])
    cw, ch = clean_im.size
    avg_sp = sum(st.sp for st in job.staves) / max(1, len(job.staves))

    # Extract left clef+key header strip from clean_im (before first note of bar 1) for bar > 1 windows
    hdr_strip_clean: Image.Image | None = None
    if job.measure_boxes:
        m0_x0 = max(0, int(round(job.measure_boxes[0][0] - clean_x0_page)))
        m0_anchors = anchors_by_m.get(job.global_m_start) or []
        first_note_x = min((a["cx_clean"] for a in m0_anchors), default=m0_x0 + 8.5 * avg_sp)
        hdr_x0 = max(0, m0_x0 - int(round(1.6 * avg_sp)))
        hdr_x1 = min(cw, max(hdr_x0 + int(round(5.0 * avg_sp)), int(round(first_note_x - 1.0 * avg_sp))))
        if hdr_x1 > hdr_x0 + 20:
            hdr_strip_clean = clean_im.crop((hdr_x0, 0, hdr_x1, ch))

    staff_colors = {
        1: ((220, 38, 38), (254, 242, 242), (248, 113, 113)),
        2: ((29, 78, 216), (239, 246, 255), (96, 165, 250)),
        3: ((15, 118, 110), (240, 253, 250), (45, 212, 191)),
        4: ((126, 34, 206), (250, 245, 255), (192, 132, 252)),
    }

    win_ranges = (
        list(win_ranges_override)
        if win_ranges_override is not None
        else _plan_density_windows(job, anchors_by_m)
    )
    out_windows: list[dict[str, Any]] = []

    for s_i, e_i in win_ranges:
        gm_a = job.global_m_start + s_i
        gm_b = job.global_m_start + e_i

        # Generous horizontal padding around barlines so repeat dots (:|| and ||:) are NEVER clipped
        pad_l = int(round(2.4 * avg_sp)) if s_i == 0 else int(round(2.0 * avg_sp))
        pad_r = int(round(2.2 * avg_sp))
        crop_x0 = max(0, int(round(job.measure_boxes[s_i][0] - clean_x0_page)) - pad_l)
        crop_x1 = min(cw, int(round(job.measure_boxes[e_i][1] - clean_x0_page)) + pad_r)
        if crop_x1 <= crop_x0 + 16:
            continue

        body = clean_im.crop((crop_x0, 0, crop_x1, ch))

        # Prepend clean clef+key reference strip for non-initial windows
        has_hdr = False
        hdr_w_raw = 0
        sep_w_raw = 8
        if s_i > 0 and hdr_strip_clean is not None:
            comb = Image.new("RGB", (hdr_strip_clean.width + sep_w_raw + body.width, ch), (255, 255, 255))
            # Slight cool blue tint on reference header only
            comb.paste(hdr_strip_clean, (0, 0))
            cd = ImageDraw.Draw(comb)
            cd.rectangle([hdr_strip_clean.width, 0, hdr_strip_clean.width + sep_w_raw - 1, ch], fill=(219, 234, 254))
            cd.line([(hdr_strip_clean.width + sep_w_raw // 2, 0), (hdr_strip_clean.width + sep_w_raw // 2, ch)], fill=(59, 130, 246), width=2)
            comb.paste(body, (hdr_strip_clean.width + sep_w_raw, 0))
            body = comb
            has_hdr = True
            hdr_w_raw = hdr_strip_clean.width + sep_w_raw

        # High zoom while keeping width <= 2600px so LLM API doesn't shrink it
        target_scale = 4.0 if body.width <= 650 else (3.0 if body.width <= 860 else min(3.0, 2600.0 / max(1, body.width)))
        target_scale = max(1.25, target_scale)

        bw_z = int(round(body.width * target_scale))
        bh_z = int(round(body.height * target_scale))
        body_z = body.resize((bw_z, bh_z), Image.Resampling.LANCZOS)

        # ---- IMAGE 1: High-zoom CLEAN window (measure pills & ticks ONLY in top banner, NEVER crossing staff!) ----
        banner_h = 46
        im1 = Image.new("RGB", (bw_z, banner_h + bh_z), (255, 255, 255))
        im1.paste(body_z, (0, banner_h))
        d1 = ImageDraw.Draw(im1)
        d1.rectangle([0, 0, bw_z - 1, banner_h - 1], fill=(248, 250, 252))
        d1.line([(0, banner_h - 1), (bw_z - 1, banner_h - 1)], fill=(203, 213, 225), width=2)
        f_pill = _load_font(22)
        if has_hdr:
            hx_z = int(round(hdr_w_raw * target_scale))
            d1.rectangle([0, 0, hx_z - 1, banner_h - 1], fill=(239, 246, 255))
            d1.text((10, 10), "Clef/Key Ref", fill=(30, 64, 175), font=_load_font(18))

        measures_in_win: list[dict[str, Any]] = []
        for mi in range(s_i, e_i + 1):
            gm = job.global_m_start + mi
            mx0_c = job.measure_boxes[mi][0] - clean_x0_page
            mx1_c = job.measure_boxes[mi][1] - clean_x0_page
            wx0_z = int(round((hdr_w_raw + (mx0_c - crop_x0)) * target_scale))
            wx1_z = int(round((hdr_w_raw + (mx1_c - crop_x0)) * target_scale))
            wx0_z = max(0, min(bw_z - 1, wx0_z))
            wx1_z = max(wx0_z + 10, min(bw_z - 1, wx1_z))

            # Tick marks ONLY in top banner (NEVER across staff lines or repeat barlines!)
            d1.line([(wx0_z, 4), (wx0_z, banner_h - 1)], fill=(234, 88, 12), width=3)
            d1.line([(wx1_z, 4), (wx1_z, banner_h - 1)], fill=(234, 88, 12), width=3)
            lbl = f"M{gm}"
            cx_m = (wx0_z + wx1_z) // 2
            pw_lbl = len(lbl) * 14 + 18
            d1.rounded_rectangle([cx_m - pw_lbl // 2, 7, cx_m + pw_lbl // 2, banner_h - 7], radius=6, fill=(255, 247, 237), outline=(234, 88, 12), width=2)
            d1.text((cx_m - pw_lbl // 2 + 9, 10), lbl, fill=(154, 52, 18), font=f_pill)

            measures_in_win.append({
                "global_m": gm,
                "bar_in_system": mi + 1,
                "x0": wx0_z,
                "x1": wx1_z,
                "is_overlap_left": False,
                "is_overlap_right": False,
            })

        w_stem = f"{job.unit_key}_m{gm_a:03d}-{gm_b:03d}"
        zoom_clean_name = f"{w_stem}_zoom.png"
        zoom_clean_path = zoom_clean_dir / zoom_clean_name
        im1.save(zoom_clean_path, format="PNG", optimize=True)

        # ---- IMAGE 2: Zoomed 5-Color Staff-Line Guide (+ optional #id:pitch/dur Anchor Overlay) ----
        top_band = 10 if hide_anchor_boxes else 76
        bot_band = 10 if hide_anchor_boxes else 76
        im2 = Image.new("RGB", (bw_z, top_band + banner_h + bh_z + bot_band), (255, 255, 255))
        im2.paste(im1, (0, top_band))
        d2 = ImageDraw.Draw(im2)

        # Draw crisp 1px 5-color/6-color staff-line guides across body region
        x_guide_start = int(round(hdr_w_raw * target_scale)) if has_hdr else 0
        _draw_five_color_guides(
            d2, staves_matched, x_guide_start, bw_z - 1, top_band + banner_h, target_scale, job.is_unpitched,
            clean_x_start=float(crop_x0), clean_x_end=float(crop_x1),
        )

        f_tag = _load_font(18)
        top_lanes_last_x = [-9999, -9999, -9999]
        bot_lanes_last_x = [-9999, -9999, -9999]
        win_anchor_ids: list[int] = []

        if not hide_anchor_boxes:
            for mi in range(s_i, e_i + 1):
                gm = job.global_m_start + mi
                for a in anchors_by_m.get(gm) or []:
                    if a["kind"] != "note":
                        continue
                    win_anchor_ids.append(a["anchor_id"])
                    ax = int(round((hdr_w_raw + (a["cx_clean"] - crop_x0)) * target_scale))
                    ay = int(round(a["cy_clean"] * target_scale)) + top_band + banner_h
                    if ax < x_guide_start or ax >= bw_z:
                        continue

                    st_i = int(a["staff"])
                    fg, bg, line_col = staff_colors.get(st_i, staff_colors[1])
                    r = 5
                    d2.ellipse([(ax - r, ay - r), (ax + r, ay + r)], fill=fg, outline=(255, 255, 255))

                    dur_code = DUR_ABBREV.get(str(a.get("type_draft") or ""), "")
                    dots_s = "." * int(a.get("dots") or 0)
                    label = f"#{a['anchor_id']}:{a.get('pitch_draft') or ''}/{dur_code}{dots_s}"
                    tw = len(label) * 10 + 10
                    th = 21

                    use_top = (st_i == 1) if job.n_staves > 1 else (a["anchor_id"] % 2 == 1)
                    if use_top:
                        lane = min(range(3), key=lambda ln: 0 if ax - top_lanes_last_x[ln] >= tw + 4 else 10000 + top_lanes_last_x[ln])
                        tag_y = 4 + lane * (th + 3)
                        top_lanes_last_x[lane] = ax + tw
                        d2.line([(ax, ay - r), (ax, tag_y + th)], fill=line_col, width=1)
                    else:
                        lane = min(range(3), key=lambda ln: 0 if ax - bot_lanes_last_x[ln] >= tw + 4 else 10000 + bot_lanes_last_x[ln])
                        tag_y = im2.height - bot_band + 4 + lane * (th + 3)
                        bot_lanes_last_x[lane] = ax + tw
                        d2.line([(ax, ay + r), (ax, tag_y)], fill=line_col, width=1)

                    tx0 = max(2, min(bw_z - tw - 2, ax - tw // 2))
                    d2.rectangle([(tx0, tag_y), (tx0 + tw, tag_y + th)], fill=bg, outline=fg, width=1)
                    d2.text((tx0 + 4, tag_y + 1), label, fill=fg, font=f_tag)

        anch_name = f"{w_stem}_anchored.png"
        anch_path = anchored_dir / anch_name
        im2.save(anch_path, format="PNG", optimize=True)

        out_windows.append({
            "window_file": zoom_clean_name,
            "zoom_clean_path": str(zoom_clean_path),
            "anchored_file": anch_name,
            "anchored_path": str(anch_path),
            "bar_in_system_start": s_i + 1,
            "bar_in_system_end": e_i + 1,
            "global_m_start": gm_a,
            "global_m_end": gm_b,
            "has_clef_key_reminder": has_hdr,
            "zoom_scale": round(target_scale, 2),
            "measures_in_window": measures_in_win,
            "anchor_ids": win_anchor_ids,
        })

    return out_windows


def plan_workbuddy_windows(
    job: Step4UnitJob,
    anchors_by_m: dict[int, list[dict[str, Any]]],
    density_by_m: dict[int, dict[str, Any]],
    *,
    max_window_sp: float = 64.0,
    max_sparse_bars: int = 3,
    max_sparse_notes: int = 8,
) -> list[tuple[int, int]]:
    """Adaptive per-bar window planner tuned for WorkBuddy / domestic VLM routers (~1024-1560px long edge).
    - Complex/active bars (dense notes, 16th/32nd, tuplets, grace notes, >=2 accidentals, mid-bar clefs,
      >=5 extra marks, or width >= 38 sp) get their OWN 1-bar micro-window (sp ~ 28-40px, zero encoder blur).
    - Quiet/whole-rest bars pack greedily up to 3 bars (<= max_window_sp & <= max_sparse_notes) to save time."""
    n_m = len(job.measure_boxes)
    if n_m <= 0:
        return []

    avg_sp = sum(st.sp for st in job.staves) / max(1, len(job.staves))
    avg_sp = max(6.0, avg_sp)

    def _bar_info(mi: int) -> tuple[bool, float, int]:
        gm = job.global_m_start + mi
        d = density_by_m.get(gm) or {}
        ancs = anchors_by_m.get(gm) or []
        n_notes = max(int(d.get("note_count") or 0), sum(1 for a in ancs if a.get("kind") == "note"))
        sub16 = int(d.get("sub16_count") or 0)
        sub32 = int(d.get("sub32_count") or 0)
        tup = int(d.get("det_tuplet_count") or 0) + int(d.get("tuplet_note_count") or 0)
        grace = int(d.get("grace_count") or 0)
        acc = max(int(d.get("det_accid_count") or 0), int(d.get("anchor_accid_count") or 0))
        mid_clef = int(d.get("mid_bar_clef_count") or 0)
        extra = int(d.get("total_extra_marks") or 0)
        w_sp = float(d.get("width_sp") or 0.0)
        if w_sp <= 0.0:
            w_sp = max(10.0, float(job.measure_boxes[mi][1] - job.measure_boxes[mi][0]) / avg_sp)
        is_multi = (job.n_staves >= 2 or job.is_grand)
        is_vlm_direct = is_drum_kit_job(job) or is_tab_only_job(job)
        ink_staff_v = float(d.get("ink_ratio_staff") or 0.0)
        is_empty_est = bool(d.get("is_empty_or_rest_est"))
        if is_vlm_direct:
            # Drum-kit & standalone TAB bypass Copista (n_notes == 0); never pack active bars into
            # wide 4-bar strips (sp=6px) where 16th drum fills & fret digits blur out!
            active_vlm_bar = (not job.all_rest) and ((not is_empty_est) or ink_staff_v >= 0.04)
            return active_vlm_bar, w_sp, (1 if active_vlm_bar else 0)
        is_dense = (
            n_notes >= (5 if is_multi else 6)
            or sub16 >= 2
            or sub32 >= 1
            or tup >= 1
            or grace >= 1
            or acc >= 2
            or mid_clef >= 1
            or extra >= 5
            or (n_notes >= 3 and w_sp >= 38.0)
            or (is_multi and n_notes >= 4 and extra >= 3)
        )
        return is_dense, w_sp, n_notes

    infos = [_bar_info(i) for i in range(n_m)]
    wins: list[tuple[int, int]] = []
    i = 0
    while i < n_m:
        dense_i, sp_i, notes_i = infos[i]
        if dense_i:
            wins.append((i, i))
            i += 1
            continue
        j = i
        acc_sp = sp_i
        acc_notes = notes_i
        is_zero_i = (notes_i == 0)
        while (j + 1) < n_m:
            dense_nxt, sp_nxt, notes_nxt = infos[j + 1]
            if dense_nxt:
                break
            # Keep pure 0-note empty bars cleanly separated from active note bars so prepare can auto-skip them!
            if (notes_nxt == 0) != is_zero_i:
                break
            bar_lim = 8 if is_zero_i else max_sparse_bars
            sp_lim = 400.0 if is_zero_i else max_window_sp
            if (j - i + 1) >= bar_lim:
                break
            if acc_sp + sp_nxt > sp_lim:
                break
            if acc_notes + notes_nxt > max_sparse_notes:
                break
            j += 1
            acc_sp += sp_nxt
            acc_notes += notes_nxt
        wins.append((i, j))
        i = j + 1
    return wins


def _copista_bar_raw_quarter_sum(ancs: list[dict[str, Any]]) -> tuple[float | None, bool]:
    """Compute onset-collapsed raw quarter-note duration sum for one bar's Copista anchors.
    Returns (sum_q, has_compound_clue) where sum_q is None if <2 active attacks."""
    from fractions import Fraction

    _TQ = {
        "breve": Fraction(8, 1),
        "whole": Fraction(4, 1),
        "half": Fraction(2, 1),
        "quarter": Fraction(1, 1),
        "eighth": Fraction(1, 2),
        "16th": Fraction(1, 4),
        "32nd": Fraction(1, 8),
        "64th": Fraction(1, 16),
    }
    total = Fraction(0, 1)
    n_atk = 0
    prev_cx: float | None = None
    prev_kind: str = ""
    has_dotted_beat = False
    for a in ancs:
        if not isinstance(a, dict):
            continue
        k = str(a.get("kind") or "note").strip().lower()
        if k not in ("note", "rest") or a.get("grace"):
            continue
        cx_raw = a.get("cx_clean")
        cx_val = float(cx_raw) if isinstance(cx_raw, (int, float)) else None
        is_ch = bool(a.get("chord"))
        if (
            not is_ch
            and k == "note"
            and prev_kind == "note"
            and cx_val is not None
            and prev_cx is not None
            and abs(cx_val - prev_cx) <= 5.0
        ):
            is_ch = True
        if is_ch:
            continue
        dt = str(a.get("type_draft") or "").strip().lower()
        bq = _TQ.get(dt)
        if bq is None:
            continue
        dots_n = int(a.get("dots") or 0)
        if dots_n == 1:
            bq = bq * Fraction(3, 2)
            if dt in ("quarter", "half"):
                has_dotted_beat = True
        elif dots_n == 2:
            bq = bq * Fraction(7, 4)
        tup_d = a.get("tuplet_draft")
        if isinstance(tup_d, dict) and int(tup_d.get("actual") or 0) > 0 and int(tup_d.get("normal") or 0) > 0:
            bq = bq * Fraction(int(tup_d["normal"]), int(tup_d["actual"]))
        total += bq
        n_atk += 1
        prev_cx = cx_val
        prev_kind = k
    if n_atk < 2:
        return None, False
    # 12/24 subdivisions (e.g. 4x6 16ths or 4x3 8ths) also strongly indicate compound 12/8 when total == 6.0
    if total == Fraction(6, 1) and n_atk in (12, 24):
        has_dotted_beat = True
    return round(float(total), 3), has_dotted_beat


def _analyze_bar_beam_grouping(ancs: list[dict[str, Any]]) -> tuple[int, int, int]:
    """Music-theory beam-grouping (音值组合法) detector for unprinted mid-score pages.
    Returns (compound_group_hits, simple_group_hits, dotted_beat_hits) from a single bar's anchors:
      - compound_group_hits: beamed runs split by horizontal gaps into 3-note or 6-note groups (12/8, 6/8, 9/8)
      - simple_group_hits: beamed runs split by horizontal gaps into 2-note or 4-note groups (6/4, 3/4, 4/4)
      - dotted_beat_hits: quarter./half./whole. dotted compound-beat units."""
    comp_g = 0
    simp_g = 0
    dotted_b = 0
    runs: list[list[float]] = []
    cur_run: list[float] = []
    prev_cx: float | None = None
    prev_kind = ""

    for a in ancs:
        if not isinstance(a, dict) or a.get("grace"):
            continue
        k = str(a.get("kind") or "note").strip().lower()
        cx_raw = a.get("cx_clean")
        cx_v = float(cx_raw) if isinstance(cx_raw, (int, float)) else None
        if k == "rest":
            if len(cur_run) >= 6:
                runs.append(cur_run)
            cur_run = []
            prev_kind = "rest"
            prev_cx = cx_v
            continue
        if k != "note":
            continue
        is_ch = bool(a.get("chord")) or (
            prev_kind == "note" and cx_v is not None and prev_cx is not None and abs(cx_v - prev_cx) <= 5.0
        )
        if is_ch:
            continue
        dt = str(a.get("type_draft") or "").strip().lower()
        dots_n = int(a.get("dots") or 0)
        if dots_n == 1 and dt in ("quarter", "half", "whole"):
            dotted_b += 1
        if dt in ("eighth", "16th", "32nd") and cx_v is not None:
            cur_run.append(cx_v)
        else:
            if len(cur_run) >= 6:
                runs.append(cur_run)
            cur_run = []
        prev_kind = "note"
        prev_cx = cx_v
    if len(cur_run) >= 6:
        runs.append(cur_run)

    for r in runs:
        dxs = [r[i + 1] - r[i] for i in range(len(r) - 1) if r[i + 1] > r[i]]
        if len(dxs) < 5:
            continue
        med_dx = float(np.median(dxs))
        if med_dx < 4.0:
            continue
        # Beam breaks create visible horizontal gaps (> 1.32x intra-beam notehead spacing)
        grp_sz = 1
        groups: list[int] = []
        for dx in dxs:
            if dx > 1.32 * med_dx:
                groups.append(grp_sz)
                grp_sz = 1
            else:
                grp_sz += 1
        groups.append(grp_sz)
        if len(groups) >= 2:
            for g in groups:
                if g in (3, 6):
                    comp_g += 1
                elif g in (2, 4):
                    simp_g += 1
    return comp_g, simp_g, dotted_b


def _bar_q_to_suggested_meters(bar_q: float, *, prefer_compound: bool = False) -> list[str]:
    """Map a clean quarter-note bar length to standard musical time signatures."""
    q_r = round(float(bar_q) * 4.0) / 4.0
    mapping = {
        1.5: ["3/8"],
        2.0: ["2/4"],
        2.5: ["5/8"],
        3.0: ["6/8", "3/4"] if prefer_compound else ["3/4", "6/8"],
        3.5: ["7/8"],
        4.0: ["4/4", "2/2"],
        4.5: ["9/8"],
        5.0: ["5/4"],
        6.0: ["12/8", "3/2", "6/4"] if prefer_compound else ["3/2", "12/8", "6/4"],
        7.5: ["15/8"],
        8.0: ["4/2", "8/4"],
    }
    return list(mapping.get(q_r, []))


def _copista_cross_hand_quarter_sum(anchors: list[dict[str, Any]]) -> tuple[float, float, int]:
    """Estimate (cross_hand_q, max_single_voice_q, note_count) from Step 4a anchors for cadenza pre-screening.
    Cross-hand onset clustering (<=8px) accurately measures alternating-hand piano cadenzas (e.g. Ravel)."""
    _DUR_Q = {
        "maxima": 32.0, "long": 16.0, "breve": 8.0, "whole": 4.0, "half": 2.0,
        "quarter": 1.0, "eighth": 0.5, "16th": 0.25, "32nd": 0.125, "64th": 0.0625, "128th": 0.03125,
    }
    non_grace = [a for a in (anchors or []) if isinstance(a, dict) and not a.get("grace")]
    note_n = sum(1 for a in non_grace if str(a.get("kind") or "note") == "note")
    by_sv: dict[tuple[int, int], float] = {}
    for a in non_grace:
        if a.get("chord"):
            continue
        k = (int(a.get("staff") or 1), int(a.get("voice") or 1))
        d = _DUR_Q.get(str(a.get("type_draft") or "").strip().lower(), 0.25)
        dots_n = int(a.get("dots") or 0)
        if dots_n == 1:
            d *= 1.5
        elif dots_n == 2:
            d *= 1.75
        by_sv[k] = by_sv.get(k, 0.0) + d
    max_sv_q = max(by_sv.values()) if by_sv else 0.0

    xs = sorted(non_grace, key=lambda a: float(a.get("cx_clean") or 0.0))
    onsets: list[list[dict[str, Any]]] = []
    for a in xs:
        cx_v = float(a.get("cx_clean") or 0.0)
        if onsets and abs(cx_v - float(onsets[-1][0].get("cx_clean") or 0.0)) <= 8.0:
            onsets[-1].append(a)
        else:
            onsets.append([a])
    cross_q = 0.0
    for grp in onsets:
        qs = []
        for a in grp:
            d = _DUR_Q.get(str(a.get("type_draft") or "").strip().lower(), 0.25)
            dots_n = int(a.get("dots") or 0)
            if dots_n == 1:
                d *= 1.5
            elif dots_n == 2:
                d *= 1.75
            qs.append(d)
        cross_q += min(qs) if qs else 0.0
    return round(cross_q, 3), round(max_sv_q, 3), note_n


def compute_cross_staff_meter_candidates(
    jobs: list[Step4UnitJob],
    s4a_by_uk: dict[str, dict[str, Any]],
) -> dict[int, dict[str, Any]]:
    """Aggregate zero-cost Copista-28m meterSig_* detections vertically across all 5-line staves
    in each system, AND compute cross-staff raw duration-sum consensus for unprinted mid-score pages.
    Returns confidence-tiered candidates per global_m:
      - 'high': >=4 five-line staves in system, >=3 staves agree on the same concrete meter (>=65% share, avg_conf>=0.50)
      - 'carry': >=4 five-line staves in system, 0 meterSig detections on bar_in_system > 1 (continues previous bar)
      - 'visual_check': split vote, rare 'x' meter, bar_in_system==1 without consensus, or <4 staves (solo/piano/band)"""
    by_sys: dict[tuple[int, int], list[Step4UnitJob]] = {}
    for j in jobs:
        by_sys.setdefault((int(j.page_no), int(j.system_idx)), []).append(j)

    _CLEAN_BAR_QS = {1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.5, 8.0}
    page_dur_votes: dict[float, int] = {}
    page_dur_compound: dict[float, int] = {}
    per_gm_dur_votes: dict[int, dict[float, int]] = {}
    per_gm_dur_compound: dict[int, dict[float, int]] = {}
    per_gm_cadenza_stats: dict[int, dict[str, Any]] = {}

    out: dict[int, dict[str, Any]] = {}
    for (_, _), sys_jobs in sorted(by_sys.items()):
        sys_jobs.sort(key=lambda x: int(x.unit_idx))
        ref_job = sys_jobs[0]
        n_bars = len(ref_job.measure_boxes)
        if n_bars <= 0:
            continue

        # Count only 5-line pitched/standard staves where Copista meterSig detector runs
        eligible_jobs = [
            j for j in sys_jobs
            if not bool(getattr(j, "is_tab_pair", False))
            and str(j.staff_type or "5-line").strip().lower() not in ("1-line", "tab", "drum-kit")
        ]
        n_staves_eff = sum(int(j.n_staves or 1) for j in eligible_jobs)

        for mi in range(n_bars):
            gm = ref_job.global_m_start + mi
            bis = mi + 1
            vote_counts: dict[str, int] = {}
            vote_confs: dict[str, list[float]] = {}
            total_votes = 0
            gm_q_votes: dict[float, int] = {}
            gm_q_comp: dict[float, int] = {}

            gm_max_notes = 0
            gm_max_cross_q = 0.0
            gm_max_sv_q = 0.0
            gm_has_rests = False
            gm_max_st_voices = 1
            gm_min_cross_ov = 1.0
            gm_max_sv_onsets = 0
            gm_max_total_onsets = 0
            gm_max_n_staves = 1
            for j in eligible_jobs:
                u4a = s4a_by_uk.get(j.unit_key) or {}
                m_entry = next((m for m in (u4a.get("measures") or []) if int(m.get("global_m") or 0) == gm), None)
                d = (m_entry or {}).get("density") or {}
                if m_entry is not None:
                    _ancs_gm = list(m_entry.get("anchors") or [])
                    _cq, _svq, _nn = _copista_cross_hand_quarter_sum(_ancs_gm)
                    if _nn > gm_max_notes:
                        gm_max_notes = _nn
                    if _cq > gm_max_cross_q:
                        gm_max_cross_q = _cq
                    if _svq > gm_max_sv_q:
                        gm_max_sv_q = _svq
                    if any(str(a.get("kind") or "note") == "rest" for a in _ancs_gm):
                        gm_has_rests = True
                    _ns_j = int(j.n_staves or 1)
                    if _ns_j > gm_max_n_staves:
                        gm_max_n_staves = _ns_j
                    _sp_j = max(6.0, sum(st.sp for st in (j.staves or [])) / max(1, len(j.staves or []))) if getattr(j, "staves", None) else 10.0
                    _notes_ng = [a for a in _ancs_gm if str(a.get("kind") or "note") == "note" and not a.get("grace")]
                    _sv_by_st: dict[int, set[int]] = {}
                    _sv_onsets: dict[tuple[int, int], int] = {}
                    for _a_c in _notes_ng:
                        _si_c = int(_a_c.get("staff") or 1)
                        _vi_c = int(_a_c.get("voice") or 1)
                        _sv_by_st.setdefault(_si_c, set()).add(_vi_c)
                        if not _a_c.get("chord"):
                            _sv_onsets[(_si_c, _vi_c)] = _sv_onsets.get((_si_c, _vi_c), 0) + 1
                    for _vs_s in _sv_by_st.values():
                        if len(_vs_s) > gm_max_st_voices:
                            gm_max_st_voices = len(_vs_s)
                    if _sv_onsets:
                        gm_max_sv_onsets = max(gm_max_sv_onsets, max(_sv_onsets.values()))
                    # Count distinct onset clusters across both hands & measure cross-hand X overlap
                    _st_xs: dict[int, list[float]] = {}
                    for _a_c in _notes_ng:
                        _si_c = int(_a_c.get("staff") or 1)
                        _st_xs.setdefault(_si_c, []).append(float(_a_c.get("cx_clean") or 0.0))
                    _st_onsets: dict[int, list[float]] = {}
                    for _si_c, _xs_raw in _st_xs.items():
                        _xs_raw.sort()
                        _cl_x: list[float] = []
                        for _xv in _xs_raw:
                            if not _cl_x or _xv - _cl_x[-1] > 0.6 * _sp_j:
                                _cl_x.append(_xv)
                        _st_onsets[_si_c] = _cl_x
                    _tot_on = sum(len(v) for v in _st_onsets.values())
                    if _tot_on > gm_max_total_onsets:
                        gm_max_total_onsets = _tot_on
                    if len(_st_onsets) >= 2:
                        _sts_sorted = sorted(_st_onsets.keys())
                        _o1, _o2 = _st_onsets[_sts_sorted[0]], _st_onsets[_sts_sorted[1]]
                        if len(_o1) >= 2 and len(_o2) >= 2:
                            _sh, _lg = (_o2, _o1) if len(_o2) <= len(_o1) else (_o1, _o2)
                            _ov = sum(1 for _x in _sh if any(abs(_x - _y) <= 0.9 * _sp_j for _y in _lg)) / float(len(_sh))
                            if _ov < gm_min_cross_ov:
                                gm_min_cross_ov = _ov
                # Collect cross-staff raw duration sum from single-staff, single-voice active bars
                if int(j.n_staves or 1) == 1 and int(d.get("voice_count") or 1) <= 1 and m_entry is not None:
                    rq, is_comp_q = _copista_bar_raw_quarter_sum(list(m_entry.get("anchors") or []))
                    if rq is not None and rq in _CLEAN_BAR_QS:
                        gm_q_votes[rq] = gm_q_votes.get(rq, 0) + 1
                        page_dur_votes[rq] = page_dur_votes.get(rq, 0) + 1
                        if is_comp_q:
                            gm_q_comp[rq] = gm_q_comp.get(rq, 0) + 1
                            page_dur_compound[rq] = page_dur_compound.get(rq, 0) + 1
                ms_list = list(d.get("det_meter_sigs") or [])
                if not ms_list:
                    continue
                # At most 1 vote per unit (highest-conf opening meterSig) so double-detections don't bias vote
                best = ms_list[0]
                val = str(best.get("value") or "").strip()
                cf = float(best.get("conf") or 0.0)
                if not val:
                    continue
                vote_counts[val] = vote_counts.get(val, 0) + 1
                vote_confs.setdefault(val, []).append(cf)
                total_votes += 1

            per_gm_dur_votes[gm] = gm_q_votes
            per_gm_dur_compound[gm] = gm_q_comp
            per_gm_cadenza_stats[gm] = {
                "sys_bars": n_bars,
                "max_notes": gm_max_notes,
                "est_q": gm_max_cross_q,
                "max_sv_q": gm_max_sv_q,
                "has_rests": gm_has_rests,
                "max_st_voices": gm_max_st_voices,
                "cross_ov": round(gm_min_cross_ov, 3),
                "max_sv_onsets": gm_max_sv_onsets,
                "total_onsets": gm_max_total_onsets,
                "n_staves": gm_max_n_staves,
            }

            ranked = sorted(
                vote_counts.items(),
                key=lambda kv: (kv[1], sum(vote_confs.get(kv[0], [0.0]))),
                reverse=True,
            )
            top_val = ranked[0][0] if ranked else None
            top_cnt = ranked[0][1] if ranked else 0
            second_cnt = ranked[1][1] if len(ranked) > 1 else 0
            top_share = (top_cnt / float(total_votes)) if total_votes > 0 else 0.0
            top_avg_conf = (sum(vote_confs.get(top_val or "", [0.0])) / max(1, top_cnt)) if top_val else 0.0

            if (
                n_staves_eff >= 4
                and top_val
                and top_val != "x"
                and top_cnt >= 3
                and (top_share >= 0.65 or (top_share >= 0.58 and top_cnt >= 2 * second_cnt))
                and top_avg_conf >= 0.50
            ):
                status = "high"
                cand = top_val
            elif n_staves_eff >= 4 and total_votes == 0 and bis > 1:
                status = "carry"
                cand = None
            else:
                status = "visual_check"
                cand = top_val if (top_val and top_val != "x") else None

            out[gm] = {
                "global_m": gm,
                "bar_in_system": bis,
                "status": status,
                "candidate": cand,
                "votes": dict(ranked),
                "total_votes": total_votes,
                "eligible_staves": n_staves_eff,
                "top_share": round(top_share, 2),
                "top_avg_conf": round(top_avg_conf, 2),
            }

    # Attach cross-staff raw duration-sum consensus (crucial for isolated mid-score pages with NO printed time signature!)
    all_zero_printed = all(int(rec.get("total_votes") or 0) == 0 for rec in out.values())
    page_comp_groups = 0
    page_simp_groups = 0
    page_dotted_beats = 0
    if all_zero_printed:
        for j in jobs:
            if bool(getattr(j, "is_tab_pair", False)) or str(j.staff_type or "5-line").strip().lower() in ("1-line", "tab", "drum-kit"):
                continue
            u4a = s4a_by_uk.get(j.unit_key) or {}
            for m_e in (u4a.get("measures") or []):
                cg, sg, db = _analyze_bar_beam_grouping(list(m_e.get("anchors") or []))
                page_comp_groups += cg
                page_simp_groups += sg
                page_dotted_beats += db

    page_ranked_q = sorted(page_dur_votes.items(), key=lambda kv: (kv[1], kv[0]), reverse=True)
    page_top_q = page_ranked_q[0][0] if page_ranked_q else None
    page_top_cnt = page_ranked_q[0][1] if page_ranked_q else 0
    page_second_cnt = page_ranked_q[1][1] if len(page_ranked_q) > 1 else 0
    page_uniform_ok = (
        all_zero_printed
        and page_top_q is not None
        and page_top_cnt >= 3
        and page_top_cnt > page_second_cnt
    )
    for gm, rec in out.items():
        gm_qv = per_gm_dur_votes.get(gm) or {}
        gm_qc = per_gm_dur_compound.get(gm) or {}
        rec["raw_q_votes"] = {f"{k:g}": v for k, v in sorted(gm_qv.items(), key=lambda kv: (-kv[1], kv[0]))}
        inf_q: float | None = None
        inf_cnt = 0
        prefer_comp = False
        if page_uniform_ok and page_top_q is not None:
            # No time signature is printed anywhere on the page -> meter cannot silently change mid-page;
            # use the clear page-wide cross-staff duration consensus uniformly across all bars on the page!
            inf_q, inf_cnt = page_top_q, page_top_cnt
            prefer_comp = page_dur_compound.get(page_top_q, 0) * 2 >= page_top_cnt
        elif gm_qv:
            bt_q, bt_c = max(gm_qv.items(), key=lambda kv: (kv[1], kv[0]))
            if bt_c >= 2:
                inf_q, inf_cnt = bt_q, bt_c
                prefer_comp = gm_qc.get(bt_q, 0) * 2 >= bt_c
        if inf_q is not None:
            grouping_hint = ""
            if all_zero_printed and round(inf_q * 4.0) / 4.0 in (3.0, 6.0):
                comp_ev = page_comp_groups + page_dotted_beats
                simp_ev = page_simp_groups
                if comp_ev >= 3 and comp_ev > simp_ev * 1.5:
                    prefer_comp = True
                    target_m = "12/8" if round(inf_q * 4.0) / 4.0 == 6.0 else "6/8"
                    alt_m = "6/4 或 3/2" if target_m == "12/8" else "3/4"
                    grouping_hint = (
                        f"音值组合法证据：整页检出 {page_comp_groups} 处 3/6 音符杠分组与 {page_dotted_beats} 处附点大拍"
                        f"（vs {page_simp_groups} 处 2/4 音组），优先采纳复拍 {target_m}（勿误填 {alt_m}）"
                    )
                elif simp_ev >= 3 and simp_ev > comp_ev * 1.5:
                    prefer_comp = False
                    target_m = "6/4" if round(inf_q * 4.0) / 4.0 == 6.0 else "3/4"
                    alt_m = "12/8" if target_m == "6/4" else "6/8"
                    grouping_hint = (
                        f"音值组合法证据：整页检出 {page_simp_groups} 处 2/4 音符杠分组"
                        f"（vs {page_comp_groups} 处 3/6 音组），优先采纳单拍 {target_m}（而非 {alt_m}）"
                    )
            rec["inferred_bar_q"] = inf_q
            rec["inferred_bar_q_votes"] = inf_cnt
            rec["page_raw_q_votes"] = {f"{k:g}": v for k, v in sorted(page_dur_votes.items(), key=lambda kv: (-kv[1], kv[0]))}
            sugs = _bar_q_to_suggested_meters(inf_q, prefer_compound=prefer_comp)
            if grouping_hint and (not prefer_comp) and round(inf_q * 4.0) / 4.0 == 6.0 and "6/4" in sugs:
                sugs = ["6/4"] + [s for s in sugs if s != "6/4"]
            rec["suggested_meters_from_duration"] = sugs
            if grouping_hint:
                rec["grouping_hint"] = grouping_hint

    # Pre-screen unmeasured free-cadenza bars (e.g. Ravel Jeux d'eau full-system waterfalls + short tail)
    # using structural barline + Step 4a raw quarter-duration signals (zero false positives on regular bars).
    def _ts_str_to_q(ts_s: str | None) -> float | None:
        raw_t = str(ts_s or "").strip().upper()
        if raw_t == "C":
            return 4.0
        if raw_t in ("C|", "CUT"):
            return 2.0
        m_t = re.fullmatch(r"(\d+)\s*/\s*(\d+)", raw_t)
        if not m_t:
            return None
        bn, bt = int(m_t.group(1)), int(m_t.group(2))
        return (bn * 4.0 / bt) if (bn > 0 and bt > 0) else None

    nom_q: float | None = page_top_q if page_uniform_ok else None
    if nom_q is None:
        for rec in out.values():
            if rec.get("status") == "high" and rec.get("candidate"):
                q_cand = _ts_str_to_q(rec.get("candidate"))
                if q_cand is not None:
                    nom_q = q_cand
                    break
    if nom_q is None:
        for j in jobs:
            for tp in (j.time_signatures_prior or []):
                q_pr = _ts_str_to_q(tp.get("value") if isinstance(tp, dict) else None)
                if q_pr is not None:
                    nom_q = q_pr
                    break
            if nom_q is not None:
                break
    if nom_q is None:
        multi_sv = sorted(
            st["max_sv_q"]
            for st in per_gm_cadenza_stats.values()
            if st["sys_bars"] >= 2 and st["max_sv_q"] >= 1.5
        )
        if multi_sv:
            nom_q = float(multi_sv[len(multi_sv) // 2])
    if nom_q is None or nom_q <= 0.0:
        nom_q = 4.0

    prev_cadenza_gm: int | None = None
    for gm in sorted(out.keys()):
        rec = out[gm]
        st = per_gm_cadenza_stats.get(gm) or {}
        sys_bars = int(st.get("sys_bars") or 1)
        max_notes = int(st.get("max_notes") or 0)
        est_q = float(st.get("est_q") or 0.0)
        max_sv_q = float(st.get("max_sv_q") or 0.0)
        has_rests = bool(st.get("has_rests"))
        cross_ov = float(st.get("cross_ov") if st.get("cross_ov") is not None else 1.0)
        max_sv_onsets = int(st.get("max_sv_onsets") or 0)
        total_onsets = int(st.get("total_onsets") or 0)
        n_st_c = int(st.get("n_staves") or 1)
        is_cad = False
        cad_reason = ""
        # Strict cadenza criteria (zero false positives on normal wide 1-bar-per-system 4/4 piano bars!):
        # 1) Disjoint alternating two-hand waterfall cadenza (0 rests, cross-hand overlap <= 22%, >= 44 onsets, > 1.45*nom_q)
        # 2) Single-voice marathon cadenza (0 rests, >= 48 onsets in ONE voice so even all-32nd duration > 1.35*nom_q)
        if (
            sys_bars == 1
            and n_st_c >= 2
            and (not has_rests)
            and cross_ov <= 0.22
            and total_onsets >= 44
            and est_q >= nom_q * 1.45
        ):
            is_cad = True
            cad_reason = f"整行仅1小节无休止且左右手交替接龙(重叠{int(round(cross_ov*100))}%)，含{max_notes}音/底稿~{est_q:g}拍(远超常规{nom_q:g}拍)"
        elif (
            sys_bars == 1
            and (not has_rests)
            and max_sv_onsets >= 48
            and (max_sv_onsets * 0.125) >= nom_q * 1.35
        ):
            is_cad = True
            cad_reason = f"单声部无休止连续{max_sv_onsets}个起音(全按32分仍达{max_sv_onsets*0.125:g}拍，远超常规{nom_q:g}拍)"
        elif (
            prev_cadenza_gm == gm - 1
            and max_notes >= 4
            and max_sv_q <= nom_q * 0.55
            and est_q <= nom_q * 0.65
        ):
            is_cad = True
            cad_reason = f"紧接自由华彩行后的短收尾小节(含{max_notes}音，单声部~{max_sv_q:g}拍/总~{est_q:g}拍)"
        if is_cad:
            rec["cadenza_suspect"] = True
            rec["cadenza_est_q"] = est_q
            rec["cadenza_max_sv_q"] = max_sv_q
            rec["cadenza_max_notes"] = max_notes
            rec["cadenza_sys_bars"] = sys_bars
            rec["cadenza_reason"] = cad_reason
            prev_cadenza_gm = gm
        else:
            prev_cadenza_gm = None
    return out


def render_workbuddy_meter_strips(
    run_dir: Path,
    jobs: list[Step4UnitJob],
    s4a_by_uk: dict[str, dict[str, Any]],
    out_dir: Path,
    *,
    max_width: int = 920,
    zoom: float = 4.2,
    max_staves_per_col: int = 3,
    meter_candidates: dict[int, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Build cross-staff vertical time-signature comparison strips (compact <=920x880 near-square JPEGs).
    Stacks the 3 cleanest/emptiest staves of each system vertically at every barline opening so that even
    when a dense solo staff has crowded ink over a meter change, the resting staves above/below show
    a crystal-clear isolated time signature (e.g. 4/4, 3/4, 2/4). Wide systems split into multiple
    single-row JPEGs so neither width nor height ever exceeds ~920px (preventing router downscaling)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    by_sys: dict[tuple[int, int], list[Step4UnitJob]] = {}
    for j in jobs:
        by_sys.setdefault((int(j.page_no), int(j.system_idx)), []).append(j)

    strips: list[dict[str, Any]] = []
    f_hdr = _load_font(22)
    f_sub = _load_font(15)

    for (pno, sidx), sys_jobs in sorted(by_sys.items()):
        sys_jobs.sort(key=lambda x: int(x.unit_idx))
        ref_job = sys_jobs[0]
        n_bars = len(ref_job.measure_boxes)
        if n_bars <= 0:
            continue

        # Preload clean strip images and sort staves per bar by sparsity (cleanest/resting staves first!)
        job_ims: dict[str, Image.Image] = {}
        for j in sys_jobs:
            if Path(j.clean_path).is_file():
                job_ims[j.unit_key] = Image.open(j.clean_path).convert("RGB")
        if not job_ims:
            continue

        # Build zoomed vertical columns for every measure in this system
        cols: list[tuple[int, Image.Image]] = []
        for mi in range(n_bars):
            gm = ref_job.global_m_start + mi
            # Rank staves in this system for bar gm: fewest notes & least corridor ink first (empty rests on top!)
            scored: list[tuple[int, float, Step4UnitJob]] = []
            for j in sys_jobs:
                if j.unit_key not in job_ims or mi >= len(j.measure_boxes):
                    continue
                u4a = s4a_by_uk.get(j.unit_key) or {}
                m_entry = next((m for m in (u4a.get("measures") or []) if int(m.get("global_m") or 0) == gm), None)
                d = (m_entry or {}).get("density") or {}
                nn = int(d.get("note_count") or 0)
                ic = float(d.get("ink_ratio_corridor") or 0.0)
                scored.append((nn, ic, j))
            scored.sort(key=lambda t: (t[0], t[1], int(t[2].unit_idx)))
            picked = [t[2] for t in scored[:max_staves_per_col]]
            if not picked:
                continue

            # Crop left barline + time-sig zone from each picked staff and stack vertically
            patches: list[tuple[str, Image.Image]] = []
            col_w = 0
            for j in picked:
                im = job_ims[j.unit_key]
                avg_sp = max(6.0, sum(st.sp for st in j.staves) / max(1, len(j.staves)))
                mx0 = float(j.measure_boxes[mi][0]) - float(j.clean_bbox_px[0])
                mx1 = float(j.measure_boxes[mi][1]) - float(j.clean_bbox_px[0])
                # Bar 1 includes clef+key+meter (needs ~11 sp); bar > 1 tightly hugs barline + meter slot
                x_left = max(0, int(round(mx0 - (1.4 if mi == 0 else 0.7) * avg_sp)))
                x_right = min(im.width, int(round(min(mx1, mx0 + (11.2 if mi == 0 else 4.2) * avg_sp))))
                if x_right <= x_left + 8:
                    continue
                patch = im.crop((x_left, 0, x_right, im.height))
                # Focus tightly around top staff (j.staves[0]) +/- 2.0 sp so grand/organ/TAB-pair units
                # never blow up vertical height beyond WorkBuddy's <=920px no-downscale window
                st0 = j.staves[0]
                st_y0 = st0.y0 - j.clean_bbox_px[1]
                st_y1 = st0.y1 - j.clean_bbox_px[1]
                py0 = max(0, int(round(st_y0 - 2.0 * avg_sp)))
                py1 = min(patch.height, int(round(st_y1 + 2.0 * avg_sp)))
                patch = patch.crop((0, py0, patch.width, py1))
                max_patch_w = 270.0 if mi == 0 else 195.0
                max_patch_h = 250.0
                sc = min(
                    zoom,
                    max_patch_w / max(1, patch.width),
                    max_patch_h / max(1, patch.height),
                )
                pz = patch.resize((max(1, int(round(patch.width * sc))), max(1, int(round(patch.height * sc)))), Image.Resampling.LANCZOS)
                patches.append((f"U{j.unit_idx}", pz))
                col_w = max(col_w, pz.width)

            if not patches:
                continue
            hdr_h = 34
            sep_h = 18
            col_h = hdr_h + sum(p.height + sep_h for _, p in patches) + 6
            col_im = Image.new("RGB", (col_w + 12, col_h), (255, 255, 255))
            cd = ImageDraw.Draw(col_im)
            mc = (meter_candidates or {}).get(gm) or {}
            mc_status = str(mc.get("status") or "")
            mc_cand = str(mc.get("candidate") or "")
            if mc.get("cadenza_suspect"):
                cd.rectangle([0, 0, col_im.width - 1, hdr_h - 1], fill=(245, 243, 255))
                cd.line([(0, hdr_h - 1), (col_im.width - 1, hdr_h - 1)], fill=(124, 58, 237), width=2)
                cd.text((8, 5), f"M{gm}", fill=(109, 40, 217), font=f_hdr)
                _cq_lbl = float(mc.get("cadenza_est_q") or 0.0)
                cd.text((58, 9), f"cadenza?~{_cq_lbl:g}q", fill=(109, 40, 217), font=_load_font(13))
            elif mc_status == "high" and mc_cand:
                cd.rectangle([0, 0, col_im.width - 1, hdr_h - 1], fill=(240, 253, 250))
                cd.line([(0, hdr_h - 1), (col_im.width - 1, hdr_h - 1)], fill=(13, 148, 136), width=2)
                cd.text((8, 5), f"M{gm}", fill=(15, 118, 110), font=f_hdr)
                cd.text((64, 9), f"CNN:{mc_cand}", fill=(15, 118, 110), font=_load_font(15))
            elif mc_status == "carry":
                cd.rectangle([0, 0, col_im.width - 1, hdr_h - 1], fill=(248, 250, 252))
                cd.line([(0, hdr_h - 1), (col_im.width - 1, hdr_h - 1)], fill=(148, 163, 184), width=2)
                cd.text((8, 5), f"M{gm}", fill=(71, 85, 105), font=f_hdr)
                cd.text((64, 9), "carry", fill=(100, 116, 139), font=_load_font(15))
            else:
                cd.rectangle([0, 0, col_im.width - 1, hdr_h - 1], fill=(255, 247, 237))
                cd.line([(0, hdr_h - 1), (col_im.width - 1, hdr_h - 1)], fill=(234, 88, 12), width=2)
                cd.text((8, 5), f"M{gm}", fill=(154, 52, 18), font=f_hdr)
                if mc_status == "visual_check" and int(mc.get("eligible_staves") or 0) >= 4 and int(mc.get("total_votes") or 0) > 0:
                    cd.text((64, 9), "check!", fill=(194, 65, 12), font=_load_font(15))
                elif int(mc.get("total_votes") or 0) == 0 and mc.get("inferred_bar_q") is not None:
                    _iq = float(mc["inferred_bar_q"])
                    _sugs_l = list(mc.get("suggested_meters_from_duration") or [])
                    if mc.get("grouping_hint") and _sugs_l:
                        _lbl_q = f"~{_iq:g}q(优选{_sugs_l[0]})"
                    else:
                        _sugs = "/".join(_sugs_l[:2])
                        _lbl_q = f"~{_iq:g}q({_sugs})" if _sugs else f"~{_iq:g}q"
                    cd.text((58, 9), _lbl_q, fill=(194, 65, 12), font=_load_font(14))
            yy = hdr_h + 4
            for lbl, pz in patches:
                cd.text((6, yy), lbl, fill=(71, 85, 105), font=f_sub)
                yy += sep_h - 2
                col_im.paste(pz, (6, yy))
                yy += pz.height + 2
                cd.line([(4, yy), (col_im.width - 5, yy)], fill=(226, 232, 240), width=1)
            cols.append((gm, col_im))

        if not cols:
            continue

        # Pack columns horizontally into rows of <= max_width so every sheet stays near-square (no router blur!)
        rows: list[list[tuple[int, Image.Image]]] = []
        cur_row: list[tuple[int, Image.Image]] = []
        cur_w = 12
        for gm, cim in cols:
            if cur_row and cur_w + cim.width + 10 > max_width:
                rows.append(cur_row)
                cur_row = [(gm, cim)]
                cur_w = 12 + cim.width + 10
            else:
                cur_row.append((gm, cim))
                cur_w += cim.width + 10
        if cur_row:
            rows.append(cur_row)

        # Emit each single row (<= max_width x <= ~850px) as its own standalone near-square JPEG
        for r_idx, r in enumerate(rows, start=1):
            gms_row = [gm for gm, _ in r]
            sheet_w = min(max_width, 12 + sum(c.width + 10 for _, c in r))
            row_h = max(c.height for _, c in r)
            sheet_h = 40 + row_h + 14
            sheet = Image.new("RGB", (sheet_w, sheet_h), (241, 245, 249))
            sd = ImageDraw.Draw(sheet)
            sd.rectangle([0, 0, sheet_w - 1, 34], fill=(15, 23, 42))
            sd.text(
                (12, 6),
                f"P{pno} Sys{sidx} Cross-Staff Meter Check (M{gms_row[0]}-M{gms_row[-1]})",
                fill=(248, 250, 252),
                font=_load_font(18),
            )
            xx = 10
            yy = 40
            for _, cim in r:
                sheet.paste(cim, (xx, yy))
                sd.rectangle([xx, yy, xx + cim.width - 1, yy + cim.height - 1], outline=(148, 163, 184), width=1)
                xx += cim.width + 10

            suffix = "" if len(rows) == 1 else f"_{r_idx}"
            fp = out_dir / f"p{pno:03d}_s{sidx:02d}_meters{suffix}.jpg"
            sheet.save(fp, format="JPEG", quality=93, subsampling=0)
            strips.append({
                "page_no": pno,
                "system_idx": sidx,
                "part_idx": r_idx,
                "measures": gms_row,
                "meter_strip_path": str(fp),
                "width_px": sheet.width,
                "height_px": sheet.height,
            })

    return strips


def render_workbuddy_windows(
    job: Step4UnitJob,
    staves_matched: list[dict[str, Any]],
    anchors_by_m: dict[int, list[dict[str, Any]]],
    density_by_m: dict[int, dict[str, Any]],
    wb_dir: Path,
    *,
    target_max_width: int = 920,
    target_max_height: int = 920,
    target_sp: float = 34.0,
) -> list[dict[str, Any]]:
    """Render single-image WorkBuddy-optimized JPEG plates (strictly <=920x920 near-square, zero router downscale) combining:
    - Clean original engraving with subtle translucent 5-color staff guides (ink stays crisp black)
    - Dedicated top/bottom white anchor bands (#id:pitch/dur) with thin leader ticks (never overlapping music)
    - Blue-tinted Clef/Key reference header prepended for bar_in_system > 1."""
    wb_dir.mkdir(parents=True, exist_ok=True)
    clean_im = Image.open(job.clean_path).convert("RGB")
    clean_x0_page = float(job.clean_bbox_px[0])
    cw, ch = clean_im.size
    avg_sp = max(6.0, sum(st.sp for st in job.staves) / max(1, len(job.staves)))

    hdr_strip_clean: Image.Image | None = None
    if job.measure_boxes:
        m0_x0 = max(0, int(round(job.measure_boxes[0][0] - clean_x0_page)))
        m0_anchors = anchors_by_m.get(job.global_m_start) or []
        first_note_x = min((a["cx_clean"] for a in m0_anchors), default=m0_x0 + 8.5 * avg_sp)
        hdr_x0 = max(0, m0_x0 - int(round(1.6 * avg_sp)))
        hdr_x1 = min(cw, max(hdr_x0 + int(round(5.0 * avg_sp)), int(round(first_note_x - 1.0 * avg_sp))))
        if hdr_x1 > hdr_x0 + 20:
            hdr_strip_clean = clean_im.crop((hdr_x0, 0, hdr_x1, ch))

    hide_anchors = bool(str(job.staff_type or "").strip().lower() in ("drum-kit", "tab"))
    staff_colors = {
        1: ((210, 32, 32), (254, 242, 242), (248, 130, 130)),
        2: ((29, 78, 216), (239, 246, 255), (120, 175, 250)),
        3: ((15, 118, 110), (240, 253, 250), (65, 200, 185)),
        4: ((126, 34, 206), (250, 245, 255), (192, 132, 252)),
    }

    win_ranges = plan_workbuddy_windows(job, anchors_by_m, density_by_m)
    out_windows: list[dict[str, Any]] = []

    for s_i, e_i in win_ranges:
        gm_a = job.global_m_start + s_i
        gm_b = job.global_m_start + e_i

        pad_l = int(round(1.5 * avg_sp)) if s_i == 0 else int(round(1.3 * avg_sp))
        pad_r = int(round(1.4 * avg_sp))
        crop_x0 = max(0, int(round(job.measure_boxes[s_i][0] - clean_x0_page)) - pad_l)
        crop_x1 = min(cw, int(round(job.measure_boxes[e_i][1] - clean_x0_page)) + pad_r)
        if crop_x1 <= crop_x0 + 16:
            continue

        body = clean_im.crop((crop_x0, 0, crop_x1, ch))
        has_hdr = False
        hdr_w_raw = 0
        sep_w_raw = 8
        if s_i > 0 and hdr_strip_clean is not None:
            comb = Image.new("RGB", (hdr_strip_clean.width + sep_w_raw + body.width, ch), (255, 255, 255))
            comb.paste(hdr_strip_clean, (0, 0))
            cd = ImageDraw.Draw(comb)
            cd.rectangle([hdr_strip_clean.width, 0, hdr_strip_clean.width + sep_w_raw - 1, ch], fill=(219, 234, 254))
            cd.line([(hdr_strip_clean.width + sep_w_raw // 2, 0), (hdr_strip_clean.width + sep_w_raw // 2, ch)], fill=(59, 130, 246), width=2)
            comb.paste(body, (hdr_strip_clean.width + sep_w_raw, 0))
            body = comb
            has_hdr = True
            hdr_w_raw = hdr_strip_clean.width + sep_w_raw

        banner_h = 44
        win_note_count = sum(
            1
            for mi in range(s_i, e_i + 1)
            for a in (anchors_by_m.get(job.global_m_start + mi) or [])
            if a.get("kind") == "note"
        )
        top_band = 0 if (hide_anchors or win_note_count == 0) else 86
        bot_band = 0 if (hide_anchors or win_note_count == 0 or job.n_staves == 1 or job.is_tab_pair) else 86

        # Target crisp sp (~34px) while strictly capping BOTH width AND total height <= 920px (zero router blur on grand staves!)
        avail_body_h = max(240, target_max_height - top_band - banner_h - bot_band)
        ideal_scale = target_sp / avg_sp
        cap_w_scale = float(target_max_width) / max(1.0, float(body.width))
        cap_h_scale = float(avail_body_h) / max(1.0, float(body.height))
        target_scale = max(0.55, min(4.0, ideal_scale, cap_w_scale, cap_h_scale))

        bw_z = max(1, int(round(body.width * target_scale)))
        bh_z = max(1, int(round(body.height * target_scale)))
        body_z = body.resize((bw_z, bh_z), Image.Resampling.LANCZOS)

        # Blend translucent 5-color staff guides so black noteheads & accidentals remain 100% crisp
        guide_layer = body_z.copy()
        gd = ImageDraw.Draw(guide_layer)
        x_guide_start = int(round(hdr_w_raw * target_scale)) if has_hdr else 0
        _draw_five_color_guides(
            gd, staves_matched, x_guide_start, bw_z - 1, 0, target_scale, job.is_unpitched,
            clean_x_start=float(crop_x0), clean_x_end=float(crop_x1),
        )
        body_z = Image.blend(body_z, guide_layer, alpha=0.35)

        canvas_im = Image.new("RGB", (bw_z, top_band + banner_h + bh_z + bot_band), (255, 255, 255))
        canvas_im.paste(body_z, (0, top_band + banner_h))
        d = ImageDraw.Draw(canvas_im)

        # Top measure banner
        by0 = top_band
        d.rectangle([0, by0, bw_z - 1, by0 + banner_h - 1], fill=(248, 250, 252))
        d.line([(0, by0), (bw_z - 1, by0)], fill=(226, 232, 240), width=1)
        d.line([(0, by0 + banner_h - 1), (bw_z - 1, by0 + banner_h - 1)], fill=(203, 213, 225), width=2)
        f_pill = _load_font(22)
        if has_hdr:
            hx_z = int(round(hdr_w_raw * target_scale))
            d.rectangle([0, by0, hx_z - 1, by0 + banner_h - 1], fill=(239, 246, 255))
            d.text((8, by0 + 10), "Clef/Key", fill=(30, 64, 175), font=_load_font(18))

        measures_in_win: list[dict[str, Any]] = []
        for mi in range(s_i, e_i + 1):
            gm = job.global_m_start + mi
            mx0_c = job.measure_boxes[mi][0] - clean_x0_page
            mx1_c = job.measure_boxes[mi][1] - clean_x0_page
            wx0_z = max(0, min(bw_z - 1, int(round((hdr_w_raw + (mx0_c - crop_x0)) * target_scale))))
            wx1_z = max(wx0_z + 10, min(bw_z - 1, int(round((hdr_w_raw + (mx1_c - crop_x0)) * target_scale))))
            d.line([(wx0_z, by0 + 4), (wx0_z, by0 + banner_h - 1)], fill=(234, 88, 12), width=3)
            d.line([(wx1_z, by0 + 4), (wx1_z, by0 + banner_h - 1)], fill=(234, 88, 12), width=3)
            lbl = f"M{gm}"
            cx_m = (wx0_z + wx1_z) // 2
            pw_lbl = len(lbl) * 14 + 18
            d.rounded_rectangle(
                [cx_m - pw_lbl // 2, by0 + 6, cx_m + pw_lbl // 2, by0 + banner_h - 6],
                radius=6,
                fill=(255, 247, 237),
                outline=(234, 88, 12),
                width=2,
            )
            d.text((cx_m - pw_lbl // 2 + 9, by0 + 9), lbl, fill=(154, 52, 18), font=f_pill)
            measures_in_win.append({
                "global_m": gm,
                "bar_in_system": mi + 1,
                "x0": wx0_z,
                "x1": wx1_z,
                "is_overlap_left": False,
                "is_overlap_right": False,
            })

        # Draw crisp non-overlapping anchor pills strictly inside dedicated 4-lane top/bottom white margins
        f_tag = _load_font(14)
        top_lanes = [-9999, -9999, -9999, -9999]
        bot_lanes = [-9999, -9999, -9999, -9999]
        win_anchor_ids: list[int] = []
        if not hide_anchors and top_band > 0:
            for mi in range(s_i, e_i + 1):
                gm = job.global_m_start + mi
                for a in anchors_by_m.get(gm) or []:
                    if a.get("kind") != "note":
                        continue
                    win_anchor_ids.append(a["anchor_id"])
                    ax = int(round((hdr_w_raw + (a["cx_clean"] - crop_x0)) * target_scale))
                    ay = int(round(a["cy_clean"] * target_scale)) + top_band + banner_h
                    if ax < x_guide_start or ax >= bw_z:
                        continue
                    st_i = int(a["staff"])
                    fg, bg, line_col = staff_colors.get(st_i, staff_colors[1])
                    # Tiny unobtrusive center dot on notehead (3px) + thin vertical leader into white margin
                    d.ellipse([(ax - 3, ay - 3), (ax + 3, ay + 3)], fill=fg)
                    dur_code = DUR_ABBREV.get(str(a.get("type_draft") or ""), "")
                    dots_s = "." * int(a.get("dots") or 0)
                    raw_p = str(a.get("pitch_draft") or "")
                    da_sus = str(a.get("double_accid_suspect") or "")
                    if da_sus == "flat-flat" and "bb" not in raw_p:
                        disp_p = f"{raw_p}(bb?)"
                    elif da_sus == "double-sharp" and "##" not in raw_p:
                        disp_p = f"{raw_p}(x?)"
                    else:
                        disp_p = raw_p
                    label = f"#{a['anchor_id']}:{disp_p}/{dur_code}{dots_s}"
                    tw = int(round(d.textlength(label, font=f_tag))) + 10
                    th = 18
                    tx0 = max(2, min(bw_z - tw - 2, ax - tw // 2))
                    use_top = True if bot_band == 0 else (st_i == 1)
                    if use_top:
                        lane = min(range(4), key=lambda ln: (0, ln) if tx0 >= top_lanes[ln] + 4 else (1, top_lanes[ln]))
                        tag_y = 3 + lane * (th + 2)
                        top_lanes[lane] = tx0 + tw
                        d.line([(ax, top_band), (ax, tag_y + th)], fill=line_col, width=1)
                    else:
                        lane = min(range(4), key=lambda ln: (0, ln) if tx0 >= bot_lanes[ln] + 4 else (1, bot_lanes[ln]))
                        tag_y = canvas_im.height - bot_band + 3 + lane * (th + 2)
                        bot_lanes[lane] = tx0 + tw
                        d.line([(ax, canvas_im.height - bot_band), (ax, tag_y)], fill=line_col, width=1)
                    d.rectangle([(tx0, tag_y), (tx0 + tw, tag_y + th)], fill=bg, outline=fg, width=1)
                    d.text((tx0 + 5, tag_y + 1), label, fill=fg, font=f_tag)

        w_stem = f"{job.unit_key}_m{gm_a:03d}-{gm_b:03d}"
        wb_name = f"{w_stem}_wb.jpg"
        wb_path = wb_dir / wb_name
        canvas_im.save(wb_path, format="JPEG", quality=92, subsampling=0, optimize=True)

        out_windows.append({
            "window_file": f"{w_stem}_zoom.png",
            "workbuddy_path": str(wb_path),
            "zoom_clean_path": str(wb_path),
            "anchored_path": str(wb_path),
            "bar_in_system_start": s_i + 1,
            "bar_in_system_end": e_i + 1,
            "global_m_start": gm_a,
            "global_m_end": gm_b,
            "has_clef_key_reminder": has_hdr,
            "zoom_scale": round(target_scale, 2),
            "rendered_sp": round(avg_sp * target_scale, 1),
            "width_px": canvas_im.width,
            "height_px": canvas_im.height,
            "measures_in_window": measures_in_win,
            "anchor_ids": win_anchor_ids,
            "density_summary": _aggregate_window_density(measures_in_win, density_by_m),
        })

    return out_windows


def _should_prebuild_workbuddy_macro(
    m_density: dict[str, Any] | None,
    rendered_sp: float | None,
) -> str | None:
    """Blind runtime density trigger (zero gold required) deciding whether a WorkBuddy measure
    deserves an on-demand beam-safe micro-zoom plate."""
    d = m_density or {}
    note_n = int(d.get("note_count") or 0)
    if note_n <= 0:
        return None
    accid_n = int(d.get("det_accid_count") or 0)
    dflat_n = int(d.get("det_dflat_count") or 0)
    dflat_sus = int(d.get("det_dflat_suspect_count") or 0)
    dsharp_n = int(d.get("det_dsharp_count") or 0)
    voice_n = int(d.get("voice_count") or 0)
    tuplet_n = int(d.get("det_tuplet_count") or 0)
    sub16_n = int(d.get("sub16_count") or 0)
    sub32_n = int(d.get("sub32_count") or 0)
    notes_per_10sp = float(d.get("notes_per_10sp") or 0.0)
    if dflat_n >= 1 or dsharp_n >= 1 or dflat_sus >= 1:
        return "double_accidental"
    if rendered_sp is not None and float(rendered_sp) < 18.0 and note_n >= 5:
        return "low_sp_dense"
    if note_n >= 12 or (notes_per_10sp >= 4.0 and note_n >= 8):
        return "dense_notes"
    if sub32_n >= 1 or sub16_n >= 3:
        return "dense_subdivision"
    if accid_n >= 6:
        return "dense_accidentals"
    if voice_n >= 3 and note_n >= 8:
        return "dense_polyphony"
    if tuplet_n >= 1 and note_n >= 5:
        return "dense_tuplets"
    return None


def _find_musical_seams(
    gray: np.ndarray,
    x0: int,
    x1: int,
    y0: float,
    y1: float,
    sp: float,
    anchors: list[dict[str, Any]],
    *,
    max_tile_w: float = 900.0,
    target_sp: float = 22.0,
) -> tuple[list[int], int]:
    """Find 0, 1, or 2 beam-safe horizontal split seams inside [x0, x1] for a 5-line staff.
    Avoids slicing through horizontal beams/tuplet brackets and preserves a left accidental
    keep-out zone (2.6 sp) around every detected notehead."""
    import cv2

    h_img, w_img = gray.shape[:2]
    x0 = max(0, min(w_img - 1, int(x0)))
    x1 = max(x0 + 1, min(w_img, int(x1)))
    bw = x1 - x0
    sp = max(5.0, float(sp))

    # Already sharp enough unsplit (sp >= target_sp inside max_tile_w)
    if bw <= 60 or sp * min(3.2, max_tile_w / max(1.0, float(bw))) >= float(target_sp):
        return [], 1

    vy0 = max(0, int(round(y0 - 3.8 * sp)))
    vy1 = min(h_img, int(round(y1 + 3.8 * sp)))
    if vy1 <= vy0 + 8:
        return [], 1

    strip = gray[vy0:vy1, x0:x1]
    ink = (strip < 185).astype(np.uint8)

    # Erase the 5 horizontal staff-line rows so beams/stems/noteheads stand out cleanly
    ink_nostaff = ink.copy()
    line_r = max(2, int(round(0.16 * sp)))
    for i in range(5):
        ly = int(round(y0 + i * sp)) - vy0
        r0 = max(0, ly - line_r)
        r1 = min(ink_nostaff.shape[0], ly + line_r + 1)
        ink_nostaff[r0:r1, :] = 0

    # Directional morphological opening catches horizontal/slanted beams & tuplet brackets
    kv_h = max(3, int(round(0.30 * sp)))
    kh_w = max(10, int(round(1.35 * sp)))
    k_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, kv_h))
    k_h = cv2.getStructuringElement(cv2.MORPH_RECT, (kh_w, 1))
    beam_mask = cv2.morphologyEx(cv2.dilate(ink_nostaff, k_v), cv2.MORPH_OPEN, k_h)
    beam_col = beam_mask.sum(axis=0).astype(np.float64)

    # Upper & lower beam/tuplet corridors
    u0 = max(0, int(round(y0 - 3.6 * sp)) - vy0)
    u1 = max(u0, int(round(y0 - 0.2 * sp)) - vy0)
    d0 = min(ink_nostaff.shape[0], int(round(y1 + 0.2 * sp)) - vy0)
    d1 = min(ink_nostaff.shape[0], int(round(y1 + 3.6 * sp)) - vy0)
    corridor_col = (
        ink_nostaff[u0:u1, :].sum(axis=0) + ink_nostaff[d0:d1, :].sum(axis=0)
    ).astype(np.float64)
    total_col = ink_nostaff.sum(axis=0).astype(np.float64)

    # Protect every notehead + its left accidental zone (bb / ## / natural)
    keepout = np.zeros(bw, dtype=np.float64)
    for a in anchors:
        cx = float(a.get("cx_clean") or 0.0) - float(x0)
        is_note = str(a.get("kind") or "note") == "note"
        l_pad = 2.6 * sp if is_note else 0.9 * sp
        r_pad = 1.05 * sp if is_note else 0.9 * sp
        a0 = max(0, int(round(cx - l_pad)))
        a1 = min(bw, int(round(cx + r_pad)))
        if a1 > a0:
            keepout[a0:a1] += 1.0

    kern = np.ones(5, dtype=np.float64) / 5.0
    base_cost = (
        np.convolve(keepout, kern, mode="same") * 300.0
        + np.convolve(beam_col, kern, mode="same") * 50.0
        + np.convolve(corridor_col, kern, mode="same") * 6.0
        + np.convolve(total_col, kern, mode="same") * 1.0
    )

    # Candidate k=2 (1 seam in [0.28, 0.72])
    lo2 = max(1, int(round(0.28 * bw)))
    hi2 = min(bw - 1, int(round(0.72 * bw)))
    if hi2 <= lo2:
        return [], 1
    xs2 = np.arange(lo2, hi2)
    bias2 = ((xs2 / float(bw) - 0.50) ** 2) * 80.0
    s_best2 = int(xs2[int(np.argmin(base_cost[xs2] + bias2))])
    max_half2 = max(s_best2, bw - s_best2)
    sp_k2 = sp * min(3.2, max_tile_w / max(1.0, float(max_half2)))

    # Candidate k=3 (joint 2D search with guaranteed non-overlapping minimum tile widths)
    min_edge = max(1, int(round(0.22 * bw)))
    min_mid = max(1, int(round(0.24 * bw)))
    best3_cost = 1e18
    s3_1: int | None = None
    s3_2: int | None = None
    step = 2 if bw >= 240 else 1
    if min_edge < bw - min_mid - min_edge:
        for s1 in range(min_edge, bw - min_mid - min_edge, step):
            c1 = float(base_cost[s1]) + ((s1 / float(bw) - (1.0 / 3.0)) ** 2) * 80.0
            s2_lo = max(s1 + min_mid, int(round(0.50 * bw)))
            s2_hi = bw - min_edge
            if s2_lo >= s2_hi:
                continue
            xs_s2 = np.arange(s2_lo, s2_hi, step)
            b2 = ((xs_s2 / float(bw) - (2.0 / 3.0)) ** 2) * 80.0
            tot = c1 + base_cost[xs_s2] + b2
            j = int(np.argmin(tot))
            if float(tot[j]) < best3_cost:
                best3_cost = float(tot[j])
                s3_1 = int(s1)
                s3_2 = int(xs_s2[j])

    k2_clean = (beam_col[s_best2] == 0 and keepout[s_best2] == 0)
    k3_clean = (
        s3_1 is not None
        and s3_2 is not None
        and beam_col[s3_1] == 0
        and beam_col[s3_2] == 0
        and keepout[s3_1] == 0
        and keepout[s3_2] == 0
    )

    if s3_1 is None or (sp_k2 >= 21.0 and k2_clean) or (k2_clean and not k3_clean and sp_k2 >= 18.5):
        return [x0 + s_best2], 2
    return [x0 + s3_1, x0 + s3_2], 3


def _find_grand_staff_seams(
    gray: np.ndarray,
    x0: int,
    x1: int,
    staves: list[dict[str, Any]],
    anchors: list[dict[str, Any]],
    *,
    vy0: int,
    vy1: int,
    max_tile_w: float = 900.0,
    target_sp: float = 19.0,
) -> tuple[list[int], int]:
    """Find 0, 1, 2, or 3 beam-safe vertical cut seams across a full 2-staff or 3-staff grand staff.
    Evaluates ink, beams (including inter-staff cross-staff beams!), and accidental keep-out zones
    jointly across ALL staves in the grand unit so staves stay vertically aligned and stems/beams never sever."""
    import cv2

    h_img, w_img = gray.shape[:2]
    x0 = max(0, min(w_img - 1, int(x0)))
    x1 = max(x0 + 1, min(w_img, int(x1)))
    bw = x1 - x0
    sps = [max(5.0, float(st.get("sp") or 10.0)) for st in staves]
    sp = sum(sps) / max(1, len(sps))

    if bw <= 60 or sp * min(3.2, max_tile_w / max(1.0, float(bw))) >= float(target_sp):
        return [], 1

    vy0_c = max(0, min(h_img - 1, int(vy0)))
    vy1_c = max(vy0_c + 8, min(h_img, int(vy1)))
    strip = gray[vy0_c:vy1_c, x0:x1]
    ink = (strip < 185).astype(np.uint8)

    # Erase all 5 staff lines of EVERY staff in this grand unit so cross-staff & intra-staff beams stand out
    ink_nostaff = ink.copy()
    for st in staves:
        st_sp = max(5.0, float(st.get("sp") or sp))
        st_y0 = float(st.get("y0_clean") or 0.0)
        line_r = max(2, int(round(0.16 * st_sp)))
        for i in range(5):
            ly = int(round(st_y0 + i * st_sp)) - vy0_c
            r0 = max(0, ly - line_r)
            r1 = min(ink_nostaff.shape[0], ly + line_r + 1)
            if r1 > r0:
                ink_nostaff[r0:r1, :] = 0

    kv_h = max(3, int(round(0.30 * sp)))
    kh_w = max(10, int(round(1.35 * sp)))
    k_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, kv_h))
    k_h = cv2.getStructuringElement(cv2.MORPH_RECT, (kh_w, 1))
    beam_mask = cv2.morphologyEx(cv2.dilate(ink_nostaff, k_v), cv2.MORPH_OPEN, k_h)
    beam_col = beam_mask.sum(axis=0).astype(np.float64)
    total_col = ink_nostaff.sum(axis=0).astype(np.float64)

    # Protect every notehead + its left accidental zone across ALL staves of the grand unit
    keepout = np.zeros(bw, dtype=np.float64)
    for a in anchors:
        cx = float(a.get("cx_clean") or 0.0) - float(x0)
        is_note = str(a.get("kind") or "note") == "note"
        l_pad = 3.2 * sp if is_note else 0.9 * sp
        r_pad = 1.2 * sp if is_note else 0.9 * sp
        a0 = max(0, int(round(cx - l_pad)))
        a1 = min(bw, int(round(cx + r_pad)))
        if a1 > a0:
            keepout[a0:a1] += 1.0

    kern = np.ones(5, dtype=np.float64) / 5.0
    base_cost = (
        np.convolve(keepout, kern, mode="same") * 300.0
        + np.convolve(beam_col, kern, mode="same") * 60.0
        + np.convolve(total_col, kern, mode="same") * 1.5
    )

    # Candidate k=2 (1 seam in [0.28, 0.72])
    lo2 = max(1, int(round(0.28 * bw)))
    hi2 = min(bw - 1, int(round(0.72 * bw)))
    if hi2 <= lo2:
        return [], 1
    xs2 = np.arange(lo2, hi2)
    bias2 = ((xs2 / float(bw) - 0.50) ** 2) * 80.0
    s_best2 = int(xs2[int(np.argmin(base_cost[xs2] + bias2))])
    max_half2 = max(s_best2, bw - s_best2)
    sp_k2 = sp * min(3.2, max_tile_w / max(1.0, float(max_half2)))
    k2_clean = (beam_col[s_best2] == 0 and keepout[s_best2] == 0)

    if sp_k2 >= target_sp and (k2_clean or bw <= 90.0 * sp):
        return [x0 + s_best2], 2

    # Candidate k=3 (2 seams)
    min_edge = max(1, int(round(0.20 * bw)))
    min_mid = max(1, int(round(0.22 * bw)))
    best3_cost = 1e18
    s3_1: int | None = None
    s3_2: int | None = None
    step = 2 if bw >= 240 else 1
    if min_edge < bw - min_mid - min_edge:
        for s1 in range(min_edge, bw - min_mid - min_edge, step):
            c1 = float(base_cost[s1]) + ((s1 / float(bw) - (1.0 / 3.0)) ** 2) * 80.0
            s2_lo = max(s1 + min_mid, int(round(0.48 * bw)))
            s2_hi = bw - min_edge
            if s2_lo >= s2_hi:
                continue
            xs_s2 = np.arange(s2_lo, s2_hi, step)
            b2 = ((xs_s2 / float(bw) - (2.0 / 3.0)) ** 2) * 80.0
            tot = c1 + base_cost[xs_s2] + b2
            j = int(np.argmin(tot))
            if float(tot[j]) < best3_cost:
                best3_cost = float(tot[j])
                s3_1 = int(s1)
                s3_2 = int(xs_s2[j])

    if s3_1 is None or s3_2 is None:
        return [x0 + s_best2], 2
    max_third = max(s3_1, s3_2 - s3_1, bw - s3_2)
    sp_k3 = sp * min(3.2, max_tile_w / max(1.0, float(max_third)))
    k3_clean = (
        beam_col[s3_1] == 0 and beam_col[s3_2] == 0 and keepout[s3_1] == 0 and keepout[s3_2] == 0
    )
    if (sp_k2 >= 18.0 and k2_clean) or (k2_clean and not k3_clean and sp_k2 >= 16.0):
        return [x0 + s_best2], 2
    if sp_k3 >= 16.5 or bw <= 155.0 * sp:
        return [x0 + s3_1, x0 + s3_2], 3

    # Candidate k=4 (3 seams for extreme ultra-wide systems > 155 sp)
    lo_m = max(1, int(round(0.38 * bw)))
    hi_m = min(bw - 1, int(round(0.62 * bw)))
    xs_m = np.arange(lo_m, hi_m)
    sm_mid = int(xs_m[int(np.argmin(base_cost[xs_m] + ((xs_m / float(bw) - 0.50) ** 2) * 80.0))])
    lo_l = max(1, int(round(0.16 * bw)))
    hi_l = max(lo_l + 1, sm_mid - max(20, int(round(0.14 * bw))))
    xs_l = np.arange(lo_l, hi_l)
    s4_1 = int(xs_l[int(np.argmin(base_cost[xs_l] + ((xs_l / float(bw) - 0.25) ** 2) * 80.0))])
    lo_r = min(bw - 2, sm_mid + max(20, int(round(0.14 * bw))))
    hi_r = max(lo_r + 1, int(round(0.84 * bw)))
    xs_r = np.arange(lo_r, hi_r)
    s4_3 = int(xs_r[int(np.argmin(base_cost[xs_r] + ((xs_r / float(bw) - 0.75) ** 2) * 80.0))])
    return [x0 + s4_1, x0 + sm_mid, x0 + s4_3], 4


def render_workbuddy_macro_views(
    job: Step4UnitJob,
    staves_matched: list[dict[str, Any]],
    anchors_by_m: dict[int, list[dict[str, Any]]],
    density_by_m: dict[int, dict[str, Any]],
    macro_dir: Path,
    *,
    rendered_sp_by_m: dict[int, float] | None = None,
    force_measures: list[int] | set[int] | None = None,
    target_max_width: int = 920,
    target_max_height: int = 920,
) -> dict[int, list[dict[str, Any]]]:
    """Render on-demand beam-safe micro-zoom JPEG plates (strictly <=920x920px, pure crisp black-on-white
    engraving without overlay clutter) for dense or save-flagged WorkBuddy measures only."""
    if (
        job.is_unpitched
        or bool(getattr(job, "is_tab_pair", False))
        or str(job.staff_type or "5-line").strip().lower() in ("drum-kit", "tab", "1-line")
    ):
        return {}

    five_line_staves = [
        st for st in (staves_matched or [])
        if int(st.get("staff_lines") or 5) == 5 and float(st.get("sp") or 0.0) > 0.0
    ]
    if not five_line_staves or not job.measure_boxes:
        return {}

    forced_set = {int(m) for m in (force_measures or ())}
    sp_map = rendered_sp_by_m or {}
    targets: list[tuple[int, int, str]] = []
    for mi in range(len(job.measure_boxes)):
        gm = job.global_m_start + mi
        if gm in forced_set:
            targets.append((mi, gm, "save_needs_fix"))
        else:
            reason = _should_prebuild_workbuddy_macro(density_by_m.get(gm), sp_map.get(gm))
            if reason:
                targets.append((mi, gm, reason))

    if not targets:
        return {}

    macro_dir.mkdir(parents=True, exist_ok=True)
    clean_im = Image.open(job.clean_path).convert("RGB")
    img_rgb = np.array(clean_im)
    gray = np.dot(img_rgb[..., :3].astype(np.float32), np.array([0.299, 0.587, 0.114], dtype=np.float32)).astype(np.uint8)
    h_img, w_img = gray.shape[:2]
    clean_x0_page = float(job.clean_bbox_px[0])

    f_title = _load_font(15)
    f_sub = _load_font(13)
    max_tile_w = max(200, int(target_max_width) - 20)
    header_h = 30
    row_hdr = 22
    gap = 8

    def _save_plate(rows_spec: list[tuple[str, np.ndarray, float]], title: str, out_path: Path) -> tuple[int, int, float]:
        n_rows = len(rows_spec)
        avail_h = max(140, int(target_max_height) - header_h - n_rows * (row_hdr + gap) - 8)
        per_row_max_h = max(110, avail_h // max(1, n_rows))
        rendered_tiles: list[tuple[str, Image.Image, float]] = []
        min_sp_px = 999.0
        for row_lbl, crop_rgb, st_sp in rows_spec:
            ch, cw = crop_rgb.shape[:2]
            sc = min(3.2, float(max_tile_w) / max(1.0, float(cw)), float(per_row_max_h) / max(1.0, float(ch)))
            nw = max(1, int(round(cw * sc)))
            nh = max(1, int(round(ch * sc)))
            tile_im = Image.fromarray(crop_rgb).resize((nw, nh), Image.Resampling.LANCZOS)
            sp_px = float(st_sp) * sc
            min_sp_px = min(min_sp_px, sp_px)
            rendered_tiles.append((f"{row_lbl}  (scale {sc:.2f}x, sp={sp_px:.1f}px)", tile_im, sp_px))

        canvas_w = min(int(target_max_width), max(t[1].width for t in rendered_tiles) + 20)
        canvas_h = header_h + sum(row_hdr + t[1].height + gap for t in rendered_tiles) + 6
        canvas = Image.new("RGB", (canvas_w, canvas_h), (245, 247, 250))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([0, 0, canvas_w, header_h], fill=(20, 30, 48))
        draw.text((10, 6), title, fill=(255, 255, 255), font=f_title)

        cur_y = header_h + 4
        for lbl_txt, tile_im, _ in rendered_tiles:
            draw.rectangle([8, cur_y, canvas_w - 8, cur_y + row_hdr], fill=(232, 242, 240))
            draw.text((14, cur_y + 3), lbl_txt, fill=(15, 110, 95), font=f_sub)
            cur_y += row_hdr
            px = max(9, (canvas_w - tile_im.width) // 2)
            draw.rectangle([8, cur_y, canvas_w - 8, cur_y + tile_im.height + 2], fill=(255, 255, 255), outline=(180, 195, 205))
            canvas.paste(tile_im, (px, cur_y + 1))
            cur_y += tile_im.height + gap

        canvas.save(out_path, format="JPEG", quality=92, subsampling=0, optimize=True)
        return canvas.width, canvas.height, round(min_sp_px if min_sp_px < 900 else 0.0, 1)

    def _ink_safe_vertical_bounds(
        tx0_i: int,
        tx1_i: int,
        base_y0: float,
        base_y1: float,
        sp_ref: float,
        *,
        hard_lo: int = 0,
        hard_hi: int | None = None,
    ) -> tuple[int, int]:
        """Keep ALL engraved ink inside clean.png (deep ledger lines, 8va, Ped., hairpins, words)
        within [tx0_i:tx1_i], trimming only pure blank white outer margins."""
        hi_lim = h_img if hard_hi is None else min(h_img, int(hard_hi))
        lo_lim = max(0, int(hard_lo))
        vy0_min = max(lo_lim, int(round(base_y0 - 3.8 * sp_ref)))
        vy1_max = min(hi_lim, int(round(base_y1 + 3.8 * sp_ref)))
        sub = gray[lo_lim:hi_lim, max(0, tx0_i) : min(w_img, tx1_i)]
        if sub.size > 0:
            row_ink = (sub < 200).sum(axis=1)
            active_rows = np.flatnonzero(row_ink >= 2)
            if active_rows.size > 0:
                pad_px = max(4, int(round(0.65 * sp_ref)))
                vy0_min = min(vy0_min, max(lo_lim, lo_lim + int(active_rows[0]) - pad_px))
                vy1_max = max(vy1_max, min(hi_lim, lo_lim + int(active_rows[-1]) + pad_px + 1))
        if vy1_max <= vy0_min + 8:
            return lo_lim, hi_lim
        return vy0_min, vy1_max

    def _slice_anchor_range_label(
        ancs_all: list[dict[str, Any]],
        cut_lo: int,
        cut_hi: int,
        *,
        is_first: bool,
        is_last: bool,
        st_nums_list: list[int],
    ) -> str:
        parts_r: list[str] = []
        for sn in st_nums_list:
            ids_s: list[int] = []
            for a in ancs_all:
                if not isinstance(a, dict) or a.get("anchor_id") is None:
                    continue
                if int(a.get("staff") or 1) != sn:
                    continue
                cx_v = float(a.get("cx_clean") or 0.0)
                if (is_first or cx_v >= float(cut_lo)) and (is_last or cx_v < float(cut_hi)):
                    ids_s.append(int(a["anchor_id"]))
            if ids_s:
                lo_id, hi_id = min(ids_s), max(ids_s)
                rng = f"#{lo_id}" if lo_id == hi_id else f"#{lo_id}-#{hi_id}"
                parts_r.append(f"S{sn}:{rng}" if len(st_nums_list) > 1 else rng)
        return (" [" + ", ".join(parts_r) + "]") if parts_r else ""

    out_map: dict[int, list[dict[str, Any]]] = {}
    for mi, gm, reason in targets:
        mx0 = max(0, int(round(job.measure_boxes[mi][0] - clean_x0_page)))
        mx1 = min(w_img, int(round(job.measure_boxes[mi][1] - clean_x0_page)))
        if mx1 <= mx0 + 16:
            continue
        m_ancs = anchors_by_m.get(gm) or []

        # Pick active staves (those with >=2 anchors, or all 5-line staves if sparse/forced)
        m_den_cur = density_by_m.get(gm) or {}
        is_ultra_dense = (
            int(m_den_cur.get("note_count") or 0) >= 14
            or int(m_den_cur.get("sub16_count") or 0) >= 4
            or float(m_den_cur.get("notes_per_10sp") or 0.0) >= 4.5
            or reason == "save_needs_fix"
        )
        # Multi-staff grand units (2-staff piano/harp, 3-staff organ/piano, etc.):
        # ALWAYS slice vertically across ALL staves united (preserving cross-staff stems,
        # inter-staff beams, upper 8va brackets, and lower Ped./dynamics in exact vertical alignment!).
        recs: list[dict[str, Any]] = []
        if len(five_line_staves) >= 2:
            gs_staves = sorted(five_line_staves, key=lambda s: float(s.get("y0_clean") or 0.0))
            st_nums = [int(s.get("staff_local_idx") or (i + 1)) for i, s in enumerate(gs_staves)]
            avg_sp_gs = sum(max(5.0, float(s.get("sp") or 10.0)) for s in gs_staves) / len(gs_staves)
            top_y0_gs = float(gs_staves[0]["y0_clean"])
            bot_y1_gs = float(gs_staves[-1]["y1_clean"])
            vy0_seam, vy1_seam = _ink_safe_vertical_bounds(mx0, mx1, top_y0_gs, bot_y1_gs, avg_sp_gs)
            gs_target_sp = 19.5 if is_ultra_dense else 16.5
            seams_gs, k_gs = _find_grand_staff_seams(
                gray,
                mx0,
                mx1,
                gs_staves,
                m_ancs,
                vy0=vy0_seam,
                vy1=vy1_seam,
                max_tile_w=float(max_tile_w),
                target_sp=gs_target_sp,
            )
            cuts_gs = [mx0] + seams_gs + [mx1]
            clef_summary = "+".join(
                f"S{int(s.get('staff_local_idx') or (i + 1))}({s.get('detected_clef') or s.get('prior_clef') or 'G2'})"
                for i, s in enumerate(gs_staves)
            )
            all_gs_rows: list[tuple[str, np.ndarray, float]] = []
            for i in range(len(cuts_gs) - 1):
                is_first_s = (i == 0)
                is_last_s = (i == len(cuts_gs) - 2)
                pad_l = int(round(0.45 * avg_sp_gs)) if is_first_s else 0
                pad_r = int(round(0.45 * avg_sp_gs)) if is_last_s else 0
                tx0 = max(0, cuts_gs[i] - pad_l)
                tx1 = min(w_img, cuts_gs[i + 1] + pad_r)
                vy0_s, vy1_s = _ink_safe_vertical_bounds(tx0, tx1, top_y0_gs, bot_y1_gs, avg_sp_gs)
                anc_tag = _slice_anchor_range_label(
                    m_ancs,
                    cuts_gs[i],
                    cuts_gs[i + 1],
                    is_first=is_first_s,
                    is_last=is_last_s,
                    st_nums_list=st_nums,
                )
                lbl_s = (
                    f"M{gm} Grand ({clef_summary}) Full Bar{anc_tag}"
                    if k_gs == 1
                    else f"M{gm} Grand Slice {i + 1}/{k_gs}{anc_tag}"
                )
                all_gs_rows.append((lbl_s, img_rgb[vy0_s:vy1_s, tx0:tx1], avg_sp_gs))

            # Auto-pack slices into <=920x920 plates: 2 slices per plate if sp>=13.5px,
            # or 1 slice per plate for tall 3-staff / deep-ledger slices so every note & expression stays razor-sharp!
            max_slice_h = max(r[1].shape[0] for r in all_gs_rows)
            avail_h_2 = max(140, int(target_max_height) - header_h - 2 * (row_hdr + gap) - 8)
            sp_if_2_rows = avg_sp_gs * min(3.2, (avail_h_2 / 2.0) / float(max(1, max_slice_h)))
            slices_per_plate = 2 if (len(all_gs_rows) >= 2 and sp_if_2_rows >= 13.5) else 1

            n_plates = (len(all_gs_rows) + slices_per_plate - 1) // slices_per_plate
            for pi in range(n_plates):
                batch = all_gs_rows[pi * slices_per_plate : (pi + 1) * slices_per_plate]
                suf = f"_p{pi + 1}" if n_plates > 1 else ""
                out_p = macro_dir / f"{job.unit_key}_m{gm:03d}_GS{suf}_macro.jpg"
                pw, ph, sp_px = _save_plate(
                    batch,
                    f"Grand-Staff Macro: M{gm} {'+'.join('S' + str(x) for x in st_nums)} ({pi + 1}/{n_plates}) — Cross-staff beams & 8va intact",
                    out_p,
                )
                recs.append({
                    "global_m": gm,
                    "staves": st_nums,
                    "path": str(out_p),
                    "slices": len(batch),
                    "total_slices": k_gs,
                    "plate_index": pi + 1,
                    "total_plates": n_plates,
                    "width_px": pw,
                    "height_px": ph,
                    "rendered_sp": sp_px,
                    "reason": reason,
                })
        else:
            # Single-staff unit (n_staves == 1): keep existing beam-safe horizontal split
            seam_target_sp = 27.5 if is_ultra_dense else 22.0
            for st in five_line_staves:
                st_idx = int(st.get("staff_local_idx") or 1)
                st_ancs = [a for a in m_ancs if int(a.get("staff") or 1) == st_idx]
                seams, k_slices = _find_musical_seams(
                    gray,
                    mx0,
                    mx1,
                    float(st["y0_clean"]),
                    float(st["y1_clean"]),
                    float(st["sp"]),
                    st_ancs,
                    max_tile_w=float(max_tile_w),
                    target_sp=seam_target_sp,
                )
                sp_v = float(st["sp"])
                cuts = [mx0] + seams + [mx1]
                clef_lbl = str(st.get("detected_clef") or st.get("prior_clef") or "G2")
                rows_spec = []
                for i in range(len(cuts) - 1):
                    is_first_s = (i == 0)
                    is_last_s = (i == len(cuts) - 2)
                    pad_l = int(round(0.45 * sp_v)) if is_first_s else 0
                    pad_r = int(round(0.45 * sp_v)) if is_last_s else 0
                    tx0 = max(0, cuts[i] - pad_l)
                    tx1 = min(w_img, cuts[i + 1] + pad_r)
                    vy0, vy1 = _ink_safe_vertical_bounds(
                        tx0, tx1, float(st["y0_clean"]), float(st["y1_clean"]), sp_v
                    )
                    anc_tag = _slice_anchor_range_label(
                        st_ancs,
                        cuts[i],
                        cuts[i + 1],
                        is_first=is_first_s,
                        is_last=is_last_s,
                        st_nums_list=[st_idx],
                    )
                    rows_spec.append((f"M{gm} S{st_idx} ({clef_lbl}) Group {i + 1}/{k_slices}{anc_tag}", img_rgb[vy0:vy1, tx0:tx1], sp_v))
                out_p = macro_dir / f"{job.unit_key}_m{gm:03d}_S{st_idx}_macro.jpg"
                pw, ph, sp_px = _save_plate(
                    rows_spec,
                    f"Beam-Safe Macro: M{gm} Staff {st_idx} ({clef_lbl}) — Check bb/##/nat, tuplets, v1/v2",
                    out_p,
                )
                recs.append({
                    "global_m": gm,
                    "staves": [st_idx],
                    "path": str(out_p),
                    "slices": k_slices,
                    "width_px": pw,
                    "height_px": ph,
                    "rendered_sp": sp_px,
                    "reason": reason,
                })

        if recs:
            out_map[gm] = recs

    return out_map


def decide_fine_grained_staff_split(
    job: Step4UnitJob,
    gm: int,
    norm_ancs: list[dict[str, Any]],
    staves_matched: list[dict[str, Any]],
    *,
    bar_q: float | None,
    is_unmeasured: bool = False,
    clean_gray: np.ndarray | None = None,
) -> dict[str, Any]:
    """100% local deterministic decision for high-density multi-staff (2-staff / 3-staff) bars:
      - 'normal'      : sparse bar or 1-staff unit -> keep standard single WorkBuddy window
      - 'staff_split' : dense 2/3-staff bar with independent hands (no cross-staff beam/cadenza) ->
                        split into S1 / S2 [/ S3] focus sub-windows with dimmed adjacent staff & beat lines
      - 'united_hd'   : dense 2/3-staff bar WITH cross-staff beaming / hand-alternation / cadenza ->
                        keep united (all staves together) and upgrade to high-res labeled beat-strip plates.
    Also computes cross-staff reference beat clock (`beat_xs`) and per-beat onset projection guide."""
    _DUR_Q = {"whole": 4.0, "half": 2.0, "quarter": 1.0, "eighth": 0.5, "16th": 0.25, "32nd": 0.125, "64th": 0.0625}

    def _aq(a: dict[str, Any]) -> float:
        if a.get("chord") or a.get("grace"):
            return 0.0
        q = _DUR_Q.get(str(a.get("type_draft") or "quarter").lower(), 1.0)
        dt = int(a.get("dots") or 0)
        if dt == 1:
            q *= 1.5
        elif dt == 2:
            q *= 1.75
        return q

    five_line = sorted(
        [s for s in (staves_matched or []) if isinstance(s, dict) and str(s.get("staff_type") or "5-line") != "tab"],
        key=lambda s: float(s.get("y0_clean") or 0.0),
    )
    if len(five_line) < 2 or job.is_unpitched or getattr(job, "is_tab_pair", False):
        return {"mode": "normal", "reason": "single_staff_or_non_5line"}

    mi = int(gm) - int(job.global_m_start)
    if mi < 0 or mi >= len(job.measure_boxes or []):
        return {"mode": "normal", "reason": "measure_idx_out_of_range"}
    clean_x0 = float(job.clean_bbox_px[0]) if job.clean_bbox_px else 0.0
    mx0 = float(job.measure_boxes[mi][0]) - clean_x0
    mx1 = float(job.measure_boxes[mi][1]) - clean_x0
    bar_w = max(1.0, mx1 - mx0)
    avg_sp = sum(max(5.0, float(s.get("sp") or 10.0)) for s in five_line) / len(five_line)
    main_sp = avg_sp * min(1.0, 920.0 / bar_w)

    notes_all = [a for a in (norm_ancs or []) if a.get("kind") == "note" and not a.get("grace")]
    is_dense = (len(notes_all) >= 28) or (main_sp < 9.0 and len(notes_all) >= 18)
    if not is_dense:
        return {"mode": "normal", "reason": f"not_dense(notes={len(notes_all)},main_sp={main_sp:.1f})"}

    st_ids = [int(s.get("staff_local_idx") or (i + 1)) for i, s in enumerate(five_line)]
    by_st: dict[int, list[dict[str, Any]]] = {si: [] for si in st_ids}
    for a in (norm_ancs or []):
        si = int(a.get("staff") or 1)
        if si in by_st:
            by_st[si].append(a)

    # 1. Compute reference beat clock `beat_xs` from the cleanest single-voice full-beat staff
    beat_xs: list[float] = []
    clock_staff: int | None = None
    beat_guide_by_staff: dict[int, list[dict[str, Any]]] = {}
    if not is_unmeasured and bar_q is not None and bar_q >= 2.0 and abs(bar_q - round(bar_q)) <= 1e-3:
        n_beats = int(round(bar_q))
        best_clk: tuple[float, int, list[float]] | None = None
        for si in st_ids:
            onsets_s = sorted(
                [a for a in by_st[si] if not a.get("chord") and not a.get("grace")],
                key=lambda x: float(x.get("cx_clean") or 0.0),
            )
            voices_s = {int(a.get("voice") or 1) for a in onsets_s}
            if len(voices_s) != 1 or len(onsets_s) < n_beats:
                continue
            # Prefer exact uniform-subdivision clock (e.g. 32x32nd, 16x16th, 8x8th) or cumulative beat sum
            cum_t = 0.0
            b_hits: dict[int, float] = {}
            for a in onsets_s:
                bi_near = int(round(cum_t))
                if 0 <= bi_near < n_beats and abs(cum_t - bi_near) <= 0.03 and bi_near not in b_hits:
                    b_hits[bi_near] = float(a.get("cx_clean") or 0.0)
                cum_t += _aq(a)
            err_b = abs(cum_t - bar_q)
            if len(b_hits) == n_beats and err_b <= 0.25:
                xs_b = [b_hits[k] for k in range(n_beats)]
                cand_score = err_b - 0.01 * len(onsets_s)
                if best_clk is None or cand_score < best_clk[0]:
                    best_clk = (cand_score, si, xs_b)
            elif len(onsets_s) >= 2 * n_beats and len(onsets_s) % n_beats == 0:
                # Even when one outlier note misread duration (e.g. 31x32nd + 1xquarter), uniform N-tick grid is exact!
                t_set = [str(a.get("type_draft") or "").lower() for a in onsets_s if a.get("kind") == "note"]
                if t_set:
                    top_t = max(set(t_set), key=t_set.count)
                    if t_set.count(top_t) >= int(0.85 * len(onsets_s)):
                        step_k = len(onsets_s) // n_beats
                        xs_b = [float(onsets_s[k * step_k].get("cx_clean") or 0.0) for k in range(n_beats)]
                        cand_score = 0.30 - 0.01 * len(onsets_s)
                        if best_clk is None or cand_score < best_clk[0]:
                            best_clk = (cand_score, si, xs_b)
        if best_clk is not None:
            _, clock_staff, beat_xs = best_clk
            # Project every OTHER staff's onsets onto this exact beat clock
            bounds_b = list(beat_xs) + [1e9]
            for si in st_ids:
                if si == clock_staff:
                    continue
                onsets_o = sorted(
                    [a for a in by_st[si] if a.get("kind") == "note" and not a.get("chord") and not a.get("grace")],
                    key=lambda x: float(x.get("cx_clean") or 0.0),
                )
                b_rows: list[dict[str, Any]] = []
                for bi in range(n_beats):
                    lo_x = (bounds_b[bi] - 1.2 * avg_sp) if bi > 0 else -1e9
                    hi_x = bounds_b[bi + 1] - 1.2 * avg_sp
                    in_b = [a for a in onsets_o if lo_x <= float(a.get("cx_clean") or 0.0) < hi_x]
                    non_w = [a for a in in_b if str(a.get("type_draft") or "").lower() != "whole"]
                    durs_b = [str(a.get("type_draft") or "?") for a in in_b]
                    hint_b = ""
                    if len(non_w) == 6 and all(str(a.get("type_draft") or "").lower() in ("16th", "32nd") for a in non_w):
                        hint_b = "6×16分→核查6:4六连音"
                    elif len(non_w) == 5 and all(str(a.get("type_draft") or "").lower() in ("16th", "32nd") for a in non_w):
                        hint_b = "5×16分→核查5:4五连音"
                    elif len(non_w) == 3 and all(str(a.get("type_draft") or "").lower() == "eighth" for a in non_w):
                        hint_b = "3×8分→核查3:2三连音"
                    elif len(in_b) == 3 and any(str(a.get("type_draft") or "").lower() == "whole" for a in in_b):
                        hint_b = "含疑假全音符+3起音→核查删除假全音符并写3:2三连音"
                    b_rows.append({
                        "beat": bi + 1,
                        "onsets": len(in_b),
                        "durs": durs_b,
                        "hint": hint_b,
                    })
                beat_guide_by_staff[si] = b_rows

    # 2. Check the 3 cross-staff beam / cadenza guards before allowing staff_split
    cannot_split_reason = ""
    if is_unmeasured or bar_q is None or bar_q <= 0.0:
        cannot_split_reason = "unmeasured_or_unknown_meter"
    if not cannot_split_reason:
        for si in st_ids:
            items_s = by_st[si]
            notes_s = [a for a in items_s if a.get("kind") == "note" and not a.get("grace")]
            if not notes_s:
                cannot_split_reason = f"staff_{si}_empty"
                break
            # Check max voice beat sum on this staff
            q_by_v: dict[int, float] = {}
            for a in items_s:
                vc = int(a.get("voice") or 1)
                q_by_v[vc] = q_by_v.get(vc, 0.0) + _aq(a)
            if max(q_by_v.values(), default=0.0) < 0.70 * bar_q:
                cannot_split_reason = f"staff_{si}_under_budget({max(q_by_v.values(), default=0.0):.2f}q<{0.70*bar_q:.2f}q)"
                break
    if not cannot_split_reason:
        # Cross-staff horizontal onset overlap (alternating cross-hand streams have low overlap <= 35%)
        xs_s1 = [float(a.get("cx_clean") or 0.0) for a in by_st[st_ids[0]] if a.get("kind") == "note" and not a.get("chord") and not a.get("grace")]
        xs_s2 = [float(a.get("cx_clean") or 0.0) for a in by_st[st_ids[1]] if a.get("kind") == "note" and not a.get("chord") and not a.get("grace")]
        sh_x, lg_x = (xs_s1, xs_s2) if len(xs_s1) <= len(xs_s2) else (xs_s2, xs_s1)
        if sh_x and lg_x:
            ov_r = sum(1 for x in sh_x if any(abs(x - y) <= 1.35 * avg_sp for y in lg_x)) / float(len(sh_x))
            if ov_r <= 0.35:
                cannot_split_reason = f"cross_staff_alternating(ov={ov_r:.2f})"
    if not cannot_split_reason and clean_gray is not None:
        # Pixel check for physical cross-staff stems spanning >= 75% of the inter-staff gap
        h_g, w_g = clean_gray.shape[:2]
        for idx_s in range(len(five_line) - 1):
            y1_u = float(five_line[idx_s].get("y1_clean") or 0.0)
            y0_d = float(five_line[idx_s + 1].get("y0_clean") or 0.0)
            gap_h = y0_d - y1_u
            if gap_h < 3.0 * avg_sp:
                continue
            gy0 = max(0, int(round(y1_u + 0.85 * avg_sp)))
            gy1 = min(h_g, int(round(y0_d - 0.85 * avg_sp)))
            gx0 = max(0, int(round(mx0 + 2.5 * avg_sp)))
            gx1 = min(w_g, int(round(mx1 - 1.0 * avg_sp)))
            if gy1 > gy0 + 8 and gx1 > gx0 + 10:
                band = (clean_gray[gy0:gy1, gx0:gx1] < 165)
                col_cov = band.mean(axis=0)
                # Count distinct narrow vertical stem strokes (width 1-4px) spanning >= 75% of inter-staff gap
                stem_runs = 0
                in_run = False
                run_w = 0
                for cval in col_cov:
                    if cval >= 0.75:
                        if not in_run:
                            in_run = True
                            run_w = 1
                        else:
                            run_w += 1
                    elif in_run:
                        if 1 <= run_w <= max(4, int(round(0.45 * avg_sp))):
                            stem_runs += 1
                        in_run = False
                        run_w = 0
                if stem_runs >= 4:
                    cannot_split_reason = f"cross_staff_stems_px({stem_runs})"
                    break

    if cannot_split_reason:
        mode = "united_hd"
    elif len(st_ids) == 2:
        mode = "paired_focus"
    else:
        mode = "staff_split"
    return {
        "mode": mode,
        "reason": cannot_split_reason or f"dense_independent_hands(notes={len(notes_all)},main_sp={main_sp:.1f})",
        "staves": st_ids,
        "clock_staff": clock_staff,
        "beat_xs": beat_xs,
        "beat_guide_by_staff": beat_guide_by_staff,
        "main_sp": round(main_sp, 1),
        "note_count": len(notes_all),
    }


def render_workbuddy_focus_plates(
    job: Step4UnitJob,
    gm: int,
    norm_ancs: list[dict[str, Any]],
    staves_matched: list[dict[str, Any]],
    out_dir: Path,
    *,
    focus_staff: int | None,
    paired_focus: bool = False,
    beat_xs: list[float] | None = None,
    max_width: int = 920,
    max_height: int = 920,
) -> list[dict[str, Any]]:
    """Render high-resolution labeled half-bar plates for dense 2-staff / 3-staff bars.
    - `paired_focus=True` (default for 2-staff piano): each plate covers ONE horizontal half-bar section
      with a compact un-faded full-bar overview on top (teal highlight box), followed by BOTH S1-focused
      (S2 cleanly faded along the widest whitespace gutter) AND S2-focused (S1 cleanly faded) stacked
      directly underneath at identical X alignment so one plate always shows that section's RH + LH together!
    - `focus_staff=k`: single-staff focused plates (used for 3-staff bars).
    - `focus_staff=None, paired_focus=False`: `united_hd` full un-faded grand-staff plates for cross-staff cadenzas."""
    out_dir.mkdir(parents=True, exist_ok=True)
    clean_p = Path(job.clean_path)
    if not clean_p.is_file():
        return []
    try:
        pil_im = Image.open(clean_p)
        img_rgb = np.asarray(pil_im.convert("RGB"))
        gray = np.asarray(pil_im.convert("L"))
    except Exception:
        return []
    if img_rgb is None or img_rgb.size == 0:
        return []
    h_img, w_img = img_rgb.shape[:2]

    mi = int(gm) - int(job.global_m_start)
    if mi < 0 or mi >= len(job.measure_boxes or []):
        return []
    clean_x0 = float(job.clean_bbox_px[0]) if job.clean_bbox_px else 0.0
    mx0 = max(0, int(round(job.measure_boxes[mi][0] - clean_x0)))
    mx1 = min(w_img, int(round(job.measure_boxes[mi][1] - clean_x0)))
    if mx1 <= mx0 + 20:
        return []

    five_line = sorted(
        [s for s in (staves_matched or []) if isinstance(s, dict) and str(s.get("staff_type") or "5-line") != "tab"],
        key=lambda s: float(s.get("y0_clean") or 0.0),
    )
    if len(five_line) < 2:
        return []
    avg_sp = sum(max(5.0, float(s.get("sp") or 10.0)) for s in five_line) / len(five_line)
    top_y0 = float(five_line[0]["y0_clean"])
    bot_y1 = float(five_line[-1]["y1_clean"])

    # Full ink-safe vertical bounds across ALL staves — NEVER chop vertically between staves!
    sub_all = gray[:, mx0:mx1]
    row_ink = (sub_all < 200).sum(axis=1)
    act_rows = np.flatnonzero(row_ink >= 2)
    vy0 = max(0, int(round(top_y0 - 2.2 * avg_sp)))
    vy1 = min(h_img, int(round(bot_y1 + 2.2 * avg_sp)))
    if act_rows.size > 0:
        pad_v = max(4, int(round(0.5 * avg_sp)))
        vy0 = min(vy0, max(0, int(act_rows[0]) - pad_v))
        vy1 = max(vy1, min(h_img, int(act_rows[-1]) + pad_v + 1))

    # Locate the widest low-ink whitespace corridor between each adjacent pair of staves so
    # fading a non-target hand cleanly softens its ENTIRE body (including downward/upward beams & 8va).
    st_ids_fl = [int(s.get("staff_local_idx") or (i + 1)) for i, s in enumerate(five_line)]
    gutters: list[int] = []
    for gi in range(len(five_line) - 1):
        y1_u = float(five_line[gi]["y1_clean"])
        y0_d = float(five_line[gi + 1]["y0_clean"])
        mid_lo = max(0, int(round(y1_u + 1.0 * avg_sp)))
        mid_hi = min(h_img - 1, int(round(y0_d - 1.0 * avg_sp)))
        if mid_hi > mid_lo + 4:
            r_ink = (gray[mid_lo : mid_hi + 1, mx0:mx1] < 190).mean(axis=1).astype(np.float32)
            kern = np.ones(min(7, len(r_ink)), dtype=np.float32) / float(min(7, len(r_ink)))
            r_sm = np.convolve(r_ink, kern, mode="same")
            r_min = float(np.min(r_sm))
            low_mask = r_sm <= (r_min + 0.035)
            best_run = (int(np.argmin(r_sm)), int(np.argmin(r_sm)))
            cur_s = -1
            for ri_m, is_lo in enumerate(low_mask):
                if is_lo and cur_s < 0:
                    cur_s = ri_m
                elif not is_lo and cur_s >= 0:
                    if (ri_m - 1 - cur_s) > (best_run[1] - best_run[0]):
                        best_run = (cur_s, ri_m - 1)
                    cur_s = -1
            if cur_s >= 0 and (len(low_mask) - 1 - cur_s) > (best_run[1] - best_run[0]):
                best_run = (cur_s, len(low_mask) - 1)
            gutters.append(mid_lo + (best_run[0] + best_run[1]) // 2)
        else:
            gutters.append(int(round(0.5 * (y1_u + y0_d))))

    def _build_faded_rgb(target_st: int | None) -> np.ndarray:
        if target_st is None or target_st not in st_ids_fl or len(five_line) < 2:
            return img_rgb
        f_pos = st_ids_fl.index(target_st)
        keep_y0 = 0 if f_pos == 0 else gutters[f_pos - 1]
        keep_y1 = h_img if f_pos == len(five_line) - 1 else gutters[f_pos]
        feather = max(5, int(round(0.65 * avg_sp)))
        alpha_row = np.full(h_img, 0.24, dtype=np.float32)
        alpha_row[keep_y0:keep_y1] = 1.0
        if keep_y0 > 0:
            f0 = max(0, keep_y0 - feather)
            if keep_y0 > f0:
                alpha_row[f0:keep_y0] = np.linspace(0.24, 1.0, keep_y0 - f0, dtype=np.float32)
        if keep_y1 < h_img:
            f1 = min(h_img, keep_y1 + feather)
            if f1 > keep_y1:
                alpha_row[keep_y1:f1] = np.linspace(1.0, 0.24, f1 - keep_y1, dtype=np.float32)
        a3 = alpha_row[:, None, None]
        return np.clip(img_rgb.astype(np.float32) * a3 + 255.0 * (1.0 - a3), 0, 255).astype(np.uint8)

    use_paired = bool(paired_focus and len(five_line) == 2)
    if use_paired:
        rgb_map: dict[int | None, np.ndarray] = {st_ids_fl[0]: _build_faded_rgb(st_ids_fl[0]), st_ids_fl[1]: _build_faded_rgb(st_ids_fl[1])}
    else:
        rgb_map = {focus_staff: _build_faded_rgb(focus_staff)}

    # Determine horizontal beat-aligned cuts for full-height plates:
    # Target 2 full-height half-bar plates (e.g. Beats 1-2 & Beats 3-4) when sp >= 12.0px,
    # or 3-4 beat plates for ultra-wide bars so every plate fills ~904px wide with ZERO wasted side margins!
    seams: list[int] = []
    avail_w = max_width - 16
    bxs = sorted(float(x) for x in (beat_xs or []) if mx0 + 2.0 * avg_sp < float(x) < mx1 - 2.0 * avg_sp)
    bar_w_px = float(mx1 - mx0)
    # Pick target plate count k_plates (2 if half-bar already yields sp >= 12.0px, else 3 or 4)
    sp_if_2 = avg_sp * min(2.35, float(avail_w) / max(1.0, bar_w_px * 0.54))
    want_k = 2 if sp_if_2 >= 12.0 else (3 if avg_sp * float(avail_w) / max(1.0, bar_w_px * 0.38) >= 12.0 else 4)
    if len(bxs) >= 2:
        # Select (want_k - 1) beat boundaries closest to equal horizontal fractions
        cand_bxs = bxs[1:] if (bxs[0] - mx0) < 0.28 * bar_w_px else bxs
        chosen_bxs: list[float] = []
        if want_k == 2 and cand_bxs:
            mid_x = mx0 + 0.50 * bar_w_px
            chosen_bxs = [min(cand_bxs, key=lambda x: abs(x - mid_x))]
        elif len(cand_bxs) >= want_k - 1:
            for ki in range(1, want_k):
                tgt_x = mx0 + (float(ki) / float(want_k)) * bar_w_px
                best_bx = min(cand_bxs, key=lambda x: abs(x - tgt_x))
                if not chosen_bxs or best_bx > chosen_bxs[-1] + 4.0 * avg_sp:
                    chosen_bxs.append(best_bx)
        else:
            chosen_bxs = list(cand_bxs)
        for bx in chosen_bxs:
            # Cut in the cleanest white gutter WELL BEFORE any accidental preceding the beat-start note
            # ([bx - 4.2*sp .. bx - 2.0*sp]) so sharps/naturals/double-sharps stay attached to their notehead!
            lo_c = max(mx0 + int(2 * avg_sp), int(round(bx - 4.2 * avg_sp)))
            hi_c = max(lo_c + 2, min(mx1 - int(2 * avg_sp), int(round(bx - 1.9 * avg_sp))))
            if hi_c > lo_c + 1:
                col_ink = (gray[vy0:vy1, lo_c:hi_c] < 185).sum(axis=0)
                best_c = lo_c + int(np.argmin(col_ink))
                if not seams or (best_c - seams[-1]) >= int(round(6.0 * avg_sp)):
                    seams.append(best_c)
    if not seams:
        seams, _ = _find_grand_staff_seams(
            gray, mx0, mx1, five_line, norm_ancs,
            vy0=vy0, vy1=vy1, max_tile_w=float(avail_w), target_sp=15.0,
        )
    cuts = [mx0] + seams + [mx1]

    # Prepare clef/key header info (pure ASCII so PIL default font renders with zero tofu boxes!)
    st_meta = {int(s.get("staff_local_idx") or (i + 1)): s for i, s in enumerate(five_line)}

    def _staff_desc(sid: int) -> str:
        sm = st_meta.get(sid) or {}
        cl = str(sm.get("effective_clef") or sm.get("detected_clef") or sm.get("prior_clef") or "G2")
        kf = sm.get("effective_key_fifths")
        if kf is None:
            kf = sm.get("prior_fifths") or 0
        return f"S{sid}:{cl}, key={kf:+d}"

    if use_paired:
        focus_title = f"M{gm} Paired RH+LH Focus ({_staff_desc(st_ids_fl[0])} | {_staff_desc(st_ids_fl[1])})"
    elif focus_staff is not None and focus_staff in st_meta:
        focus_title = f"M{gm} Full Grand-Staff (Focus {_staff_desc(focus_staff)}) - Read ONLY S{focus_staff}"
    else:
        cl_all = "+".join(
            f"S{int(s.get('staff_local_idx') or (i + 1))}:{s.get('effective_clef') or s.get('detected_clef') or 'G2'}"
            for i, s in enumerate(five_line)
        )
        focus_title = f"M{gm} HD United ({cl_all}) - Full Grand-Staff Intact"

    f_hdr = _load_font(15)
    f_sub = _load_font(13)
    f_lbl = _load_font(12)
    _DUR_SH = {"whole": "1", "half": "2", "quarter": "4", "eighth": "8", "16th": "16", "32nd": "32", "64th": "64"}
    _ST_COLOR = {1: (210, 35, 35), 2: (25, 95, 215), 3: (130, 45, 195)}
    _SUB_BG = {1: (250, 236, 236), 2: (234, 242, 252), None: (232, 242, 240)}
    _SUB_FG = {1: (165, 25, 25), 2: (20, 75, 175), None: (15, 105, 90)}

    max_music_h_per_strip = 440 if use_paired else 620

    def _render_one_strip(si_idx: int, target_st: int | None) -> tuple[str, Image.Image, float, int, int, int | None] | None:
        is_first = (si_idx == 0)
        is_last = (si_idx == len(cuts) - 2)
        pad_l = int(round(0.45 * avg_sp)) if is_first else int(round(0.65 * avg_sp))
        pad_r = int(round(0.45 * avg_sp)) if is_last else int(round(0.35 * avg_sp))
        tx0 = max(0, cuts[si_idx] - pad_l)
        tx1 = min(w_img, cuts[si_idx + 1] + pad_r)
        crop = rgb_map[target_st][vy0:vy1, tx0:tx1]
        ch, cw = crop.shape[:2]
        if cw <= 8 or ch <= 8:
            return None
        sc = min(2.35, float(avail_w) / float(cw), float(max_music_h_per_strip) / float(ch))
        sc = max(0.75, sc)
        nw = max(1, int(round(cw * sc)))
        nh = max(1, int(round(ch * sc)))
        sp_px = avg_sp * sc
        mus_im = Image.fromarray(crop).resize((nw, nh), Image.Resampling.LANCZOS)

        st_ancs: list[dict[str, Any]] = []
        for a in (norm_ancs or []):
            if a.get("kind") != "note" or a.get("grace"):
                continue
            st_a = int(a.get("staff") or 1)
            if target_st is not None and st_a != target_st:
                continue
            cx_a = float(a.get("cx_clean") or 0.0)
            if (is_first or cx_a >= float(cuts[si_idx])) and (is_last or cx_a < float(cuts[si_idx + 1])):
                st_ancs.append(a)
        st_ancs.sort(key=lambda x: (float(x.get("cx_clean") or 0.0), float(x.get("cy_clean") or 0.0)))

        top_ancs = [a for a in st_ancs if int(a.get("staff") or 1) == 1]
        bot_ancs = [a for a in st_ancs if int(a.get("staff") or 1) >= 2]

        def _needed_tiers(band: list[dict[str, Any]]) -> int:
            if not band:
                return 0
            xs_b = sorted(float(a.get("cx_clean") or 0.0) * sc for a in band)
            max_cluster = 1
            for ii in range(len(xs_b)):
                cnt_c = sum(1 for jj in range(ii, len(xs_b)) if xs_b[jj] - xs_b[ii] <= 72.0)
                if cnt_c > max_cluster:
                    max_cluster = cnt_c
            return max(min(4, max_cluster), 2 if len(band) > 5 else 1)

        top_tiers = _needed_tiers(top_ancs)
        bot_tiers = _needed_tiers(bot_ancs)
        tier_h = 20
        top_pad = top_tiers * tier_h + (8 if top_tiers else 0)
        bot_pad = bot_tiers * tier_h + (8 if bot_tiers else 0)

        strip_canvas = Image.new("RGB", (avail_w, nh + top_pad + bot_pad), (255, 255, 255))
        x_off = max(0, (avail_w - nw) // 2)
        strip_canvas.paste(mus_im, (x_off, top_pad))
        dr = ImageDraw.Draw(strip_canvas)

        for bx in bxs:
            if tx0 <= bx <= tx1:
                bx_s = x_off + int(round((bx - tx0) * sc))
                for yy in range(top_pad + 2, top_pad + nh - 2, 10):
                    dr.line([(bx_s, yy), (bx_s, min(top_pad + nh - 2, yy + 5))], fill=(0, 175, 165), width=1)

        def _draw_callout_band(band_ancs: list[dict[str, Any]], is_top: bool, n_tiers: int) -> None:
            if not band_ancs or n_tiers <= 0:
                return
            tier_right = [-9999] * n_tiers
            for idx_a, a in enumerate(band_ancs):
                st_a = int(a.get("staff") or 1)
                col = _ST_COLOR.get(st_a, (200, 40, 40))
                nx = x_off + int(round((float(a.get("cx_clean") or 0.0) - tx0) * sc))
                ny = top_pad + int(round((float(a.get("cy_clean") or 0.0) - vy0) * sc))
                r_dot = max(3, int(round(0.20 * sp_px)))
                dr.ellipse([nx - r_dot, ny - r_dot, nx + r_dot, ny + r_dot], fill=col, outline=(255, 255, 255))
                aid = a.get("anchor_id")
                ch_p = "+" if a.get("chord") else ""
                p_lbl = str(a.get("pitch_draft") or "?")
                d_lbl = _DUR_SH.get(str(a.get("type_draft") or "").lower(), "?")
                txt = f"#{aid}:{ch_p}{p_lbl}/{d_lbl}" if aid is not None else f"{ch_p}{p_lbl}/{d_lbl}"
                tw = int(dr.textlength(txt, font=f_lbl)) + 6
                bx0 = max(2, min(avail_w - tw - 2, nx - tw // 2))
                chosen_t = idx_a % n_tiers
                for t_i in range(n_tiers):
                    if bx0 >= tier_right[t_i] + 3:
                        chosen_t = t_i
                        break
                tier_right[chosen_t] = bx0 + tw
                if is_top:
                    by0 = 2 + chosen_t * tier_h
                    by1 = by0 + tier_h - 3
                    dr.line([(nx, by1), (nx, ny - r_dot)], fill=col, width=1)
                else:
                    by0 = top_pad + nh + 4 + chosen_t * tier_h
                    by1 = by0 + tier_h - 3
                    dr.line([(nx, ny + r_dot), (nx, by0)], fill=col, width=1)
                dr.rectangle([bx0, by0, bx0 + tw, by1], fill=(255, 255, 255), outline=col, width=1)
                dr.text((bx0 + 3, by0 + 1), txt, fill=col, font=f_lbl)

        _draw_callout_band(top_ancs, True, top_tiers)
        _draw_callout_band(bot_ancs, False, bot_tiers)

        ids_in = [int(a["anchor_id"]) for a in st_ancs if a.get("anchor_id") is not None]
        id_rng = f" [#{min(ids_in)}-#{max(ids_in)}]" if ids_in else ""
        if use_paired and target_st is not None:
            hand_tag = "RH" if target_st == st_ids_fl[0] else "LH"
            strip_lbl = f"Part {si_idx + 1}/{len(cuts) - 1} - Focus S{target_st} ({hand_tag}){id_rng} (sp={sp_px:.1f}px)"
        else:
            strip_lbl = f"Part {si_idx + 1}/{len(cuts) - 1}{id_rng} (sp={sp_px:.1f}px)"
        return (strip_lbl, strip_canvas, sp_px, cuts[si_idx], cuts[si_idx + 1], target_st)

    # Assemble plate batches:
    # - paired_focus: each plate = [Part k S1-focused, Part k S2-focused] stacked vertically!
    # - staff_split / united_hd: each plate = [Part k]
    batches: list[list[tuple[str, Image.Image, float, int, int, int | None]]] = []
    for si_idx in range(len(cuts) - 1):
        if use_paired:
            b_items: list[tuple[str, Image.Image, float, int, int, int | None]] = []
            for st_k in st_ids_fl:
                it_k = _render_one_strip(si_idx, st_k)
                if it_k is not None:
                    b_items.append(it_k)
            if b_items:
                batches.append(b_items)
        else:
            it_s = _render_one_strip(si_idx, focus_staff)
            if it_s is not None:
                batches.append([it_s])

    if not batches:
        return []

    # Build a crisp full-bar un-faded reference overview strip so the model always sees the whole bar's context
    full_bar_crop = img_rgb[vy0:vy1, mx0:mx1]
    fb_h, fb_w = full_bar_crop.shape[:2]
    mini_max_h = 92 if use_paired else 105
    mini_sc = min(float(avail_w) / float(max(1, fb_w)), float(mini_max_h) / float(max(1, fb_h)))
    mini_w = max(1, int(round(fb_w * mini_sc)))
    mini_h = max(1, int(round(fb_h * mini_sc)))
    mini_base_im = Image.fromarray(full_bar_crop).resize((mini_w, mini_h), Image.Resampling.LANCZOS)

    plates_out: list[dict[str, Any]] = []
    hdr_h = 24
    mini_lbl_h = 16
    mini_blk_h = mini_lbl_h + mini_h + 6
    sub_h = 20
    gap_h = 6 if use_paired else 8

    tag_s = "pair" if use_paired else (f"S{focus_staff}" if focus_staff is not None else "HD")
    for pi, batch in enumerate(batches, 1):
        tot_h = hdr_h + 4 + mini_blk_h + sum(sub_h + it[1].height + gap_h for it in batch)
        canvas = Image.new("RGB", (max_width, tot_h), (248, 250, 252))
        dr_c = ImageDraw.Draw(canvas)
        dr_c.rectangle([0, 0, max_width, hdr_h], fill=(22, 42, 62))
        dr_c.text((10, 4), f"{focus_title} ({pi}/{len(batches)})", fill=(240, 248, 255), font=f_hdr)

        # Paste compact full-bar un-faded reference overview with active-section highlight rectangle
        cy = hdr_h + 3
        dr_c.rectangle([8, cy, max_width - 8, cy + mini_lbl_h], fill=(238, 241, 246))
        dr_c.text((14, cy + 1), f"Full-Bar Context Reference (M{gm} Complete) - Teal box = magnified section below", fill=(55, 70, 90), font=f_lbl)
        cy += mini_lbl_h
        mx_off = 8 + max(0, (avail_w - mini_w) // 2)
        dr_c.rectangle([8, cy, max_width - 8, cy + mini_h + 2], fill=(255, 255, 255), outline=(195, 205, 215))
        canvas.paste(mini_base_im, (mx_off, cy + 1))
        c_lo_b, c_hi_b = batch[0][3], batch[0][4]
        hx0 = mx_off + int(round((c_lo_b - mx0) * mini_sc))
        hx1 = mx_off + int(round((c_hi_b - mx0) * mini_sc))
        dr_c.rectangle([max(mx_off, hx0), cy + 1, min(mx_off + mini_w - 1, hx1), cy + mini_h], outline=(0, 165, 155), width=2)
        cy += mini_h + 6

        min_sp_p = min(it[2] for it in batch)
        for slbl, sim, _, _, _, tst in batch:
            s_bg = _SUB_BG.get(tst if use_paired else None, (232, 242, 240))
            s_fg = _SUB_FG.get(tst if use_paired else None, (15, 105, 90))
            dr_c.rectangle([8, cy, max_width - 8, cy + sub_h], fill=s_bg)
            dr_c.text((14, cy + 3), slbl, fill=s_fg, font=f_sub)
            cy += sub_h
            canvas.paste(sim, (8, cy))
            dr_c.rectangle([8, cy, max_width - 8, cy + sim.height], outline=(185, 198, 210), width=1)
            cy += sim.height + gap_h
        out_p = out_dir / f"{job.unit_key}_m{gm:03d}_{tag_s}_p{pi}.jpg"
        canvas.save(out_p, format="JPEG", quality=92, subsampling=0, optimize=True)
        plates_out.append({
            "global_m": gm,
            "focus_staff": None if use_paired else focus_staff,
            "staves": list(st_ids_fl) if use_paired else ([focus_staff] if focus_staff is not None else list(st_ids_fl)),
            "path": str(out_p),
            "plate_index": pi,
            "total_plates": len(batches),
            "width_px": max_width,
            "height_px": tot_h,
            "rendered_sp": round(min_sp_p, 1),
            "reason": "fine_grained_paired_focus" if use_paired else "fine_grained_focus",
        })
    return plates_out


def measure_beam_stack_sp_on_gray(
    gray: np.ndarray,
    a_l: dict[str, Any],
    a_r: dict[str, Any],
    y0_s: float,
    y1_s: float,
    sp_s: float,
    *,
    stem_hint: str = "",
) -> tuple[float, str]:
    """Measure max vertical solid/tight beam-stack height (in sp) between two beamed stems on a grayscale clean image."""
    h_img, w_img = gray.shape[:2]
    dx = float(a_r.get("cx_clean") or 0.0) - float(a_l.get("cx_clean") or 0.0)
    xm0 = max(0, int(round(float(a_l.get("cx_clean") or 0.0) + 0.25 * dx)))
    xm1 = min(w_img, max(xm0 + 2, int(round(float(a_r.get("cx_clean") or 0.0) - 0.25 * dx))))
    if xm1 <= xm0 + 1:
        return 0.0, "up"
    top_nh = min(float(a_l.get("cy_clean") or y0_s), float(a_r.get("cy_clean") or y0_s))
    bot_nh = max(float(a_l.get("cy_clean") or y1_s), float(a_r.get("cy_clean") or y1_s))
    st_h = str(stem_hint or a_l.get("stem") or a_r.get("stem") or "").strip().lower()
    if st_h == "up":
        scan_sides = [("up", max(0, int(round(top_nh - 5.2 * sp_s))), max(1, int(round(top_nh - 0.55 * sp_s))))]
    elif st_h == "down":
        scan_sides = [("down", min(h_img - 1, int(round(bot_nh + 0.55 * sp_s))), min(h_img, int(round(bot_nh + 5.2 * sp_s))))]
    else:
        scan_sides = [
            ("up", max(0, int(round(top_nh - 5.2 * sp_s))), max(1, int(round(top_nh - 0.55 * sp_s)))),
            ("down", min(h_img - 1, int(round(bot_nh + 0.55 * sp_s))), min(h_img, int(round(bot_nh + 5.2 * sp_s)))),
        ]
    best_h = 0.0
    best_side = st_h if st_h in ("up", "down") else "up"
    gap_max = max(3, int(round(0.38 * sp_s)))
    for side, sy0, sy1 in scan_sides:
        if sy1 <= sy0 + 3:
            continue
        patch = gray[sy0:sy1, xm0:xm1]
        dark = patch < 185
        # Verify horizontal beam continuity first, then measure per-column vertical beam-stack thickness
        # (median across columns inside xm0..xm1) so steeply slanted 2-beams (16th) NEVER inflate into 3-beams!
        cov = dark.mean(axis=1)
        # Find candidate vertical bands where ink runs horizontally across >=45% of the gap
        band_rows = np.flatnonzero(cov >= 0.45)
        if band_rows.size == 0:
            continue
        n_cols = dark.shape[1]
        # Mask out isolated 1-2px staff lines in each column
        staff_mask = np.zeros(sy1 - sy0, dtype=bool)
        for ri in range(sy1 - sy0):
            y_abs = sy0 + ri
            if any(abs(y_abs - (y0_s + k * sp_s)) <= 1.3 for k in range(5)):
                staff_mask[ri] = True
        col_heights: list[float] = []
        for ci in range(n_cols):
            col = dark[:, ci]
            best_c_h = 0.0
            cur_s, cur_e, blank = -1, -1, 0
            for ri in range(len(col)):
                is_ink = bool(col[ri])
                if is_ink and staff_mask[ri]:
                    # Ignore thin isolated staff-line crossing (1-2px tall)
                    up_ok = (ri > 0 and bool(col[ri - 1]))
                    dn_ok = (ri + 1 < len(col) and bool(col[ri + 1]))
                    if not (up_ok and dn_ok):
                        is_ink = False
                if is_ink and cov[ri] >= 0.25:
                    if cur_s < 0:
                        cur_s = ri
                    cur_e = ri
                    blank = 0
                elif cur_s >= 0:
                    blank += 1
                    if blank > gap_max:
                        h_run = float(cur_e - cur_s + 1)
                        if h_run > best_c_h:
                            best_c_h = h_run
                        cur_s, cur_e, blank = -1, -1, 0
            if cur_s >= 0:
                h_run = float(cur_e - cur_s + 1)
                if h_run > best_c_h:
                    best_c_h = h_run
            col_heights.append(best_c_h)
        if col_heights:
            med_h = float(np.median(col_heights))
            if med_h > best_h:
                best_h = med_h
                best_side = side
    return round(best_h / max(4.0, sp_s), 2), best_side


def render_workbuddy_specialist_zoom(
    job: Step4UnitJob,
    staves_matched: list[dict[str, Any]],
    gm: int,
    anchors_bar: list[dict[str, Any]],
    requests: list[dict[str, Any]],
    out_path: Path,
    *,
    target_max_width: int = 920,
    target_max_height: int = 920,
) -> dict[str, Any] | None:
    """Render ONE high-contrast 3.5x-4.2x targeted specialist diagnostic sheet (<=920x920px)
    triggered strictly by deterministic save-time conflicts:
      - 'ledger_clef_8va': transition zone before >=3 extreme ledger-line notes (+-6 sp corridor)
        to check for missed mid-bar clefs (F4/G2/C3/C4) or 8va/8vb dashed brackets.
      - 'beam_count': 4x contrast-stretched & sharpened zoom of suspect 8th/16th/32nd/64th beam
        stacks (plus local vertical beam-thickness hints in sp) to count exact beam lines & tremolo slashes."""
    from PIL import ImageEnhance, ImageFilter

    if not requests or not job.clean_path or not Path(job.clean_path).is_file():
        return None
    mi = int(gm) - int(job.global_m_start)
    if mi < 0 or mi >= len(job.measure_boxes or []):
        return None

    clean_im = Image.open(job.clean_path).convert("RGB")
    img_rgb = np.array(clean_im)
    gray = np.dot(img_rgb[..., :3].astype(np.float32), np.array([0.299, 0.587, 0.114], dtype=np.float32)).astype(np.uint8)
    h_img, w_img = gray.shape[:2]
    clean_x0_page = float(job.clean_bbox_px[0])
    mx0 = max(0, int(round(job.measure_boxes[mi][0] - clean_x0_page)))
    mx1 = min(w_img, int(round(job.measure_boxes[mi][1] - clean_x0_page)))
    if mx1 <= mx0 + 12:
        return None

    sm_by_st = {
        int(s.get("staff_local_idx") or 1): s
        for s in (staves_matched or [])
        if isinstance(s, dict) and float(s.get("sp") or 0.0) > 0.0
    }
    if not sm_by_st:
        return None
    default_sm = sm_by_st.get(1) or next(iter(sm_by_st.values()))

    def _enhance_crop(crop_rgb: np.ndarray, scale: float) -> Image.Image:
        ch, cw = crop_rgb.shape[:2]
        nw = max(1, int(round(cw * scale)))
        nh = max(1, int(round(ch * scale)))
        im = Image.fromarray(crop_rgb).resize((nw, nh), Image.Resampling.LANCZOS)
        # Gentle contrast stretch + unsharp mask makes 1-2px hairline gaps between 32nd beams pop clearly
        im = ImageEnhance.Contrast(im).enhance(1.30)
        im = im.filter(ImageFilter.UnsharpMask(radius=1.2, percent=150, threshold=3))
        return im

    def _measure_beam_stack_sp(a_l: dict[str, Any], a_r: dict[str, Any], y0_s: float, y1_s: float, sp_s: float) -> tuple[float, str]:
        return measure_beam_stack_sp_on_gray(gray, a_l, a_r, y0_s, y1_s, sp_s)

    tiles_spec: list[tuple[str, np.ndarray, float, float | None]] = []  # (label, crop_rgb, sp, marker_x_rel)
    beam_clues_out: list[str] = []

    for req in requests:
        kind = str(req.get("kind") or "")
        st_i = int(req.get("staff") or 1)
        sm = sm_by_st.get(st_i) or default_sm
        sp_s = max(5.0, float(sm.get("sp") or 10.0))
        y0_s = float(sm.get("y0_clean") or 0.0)
        y1_s = float(sm.get("y1_clean") or (y0_s + 4.0 * sp_s))

        if kind == "ledger_clef_8va":
            x_st = float(req.get("x_start") or mx0)
            dir_s = str(req.get("direction") or "low")
            cur_cl = str(req.get("cur_clef") or "G2")
            clef_hint_x = req.get("clef_hint_x")
            clef_hint_cl = str(req.get("clef_hint") or "").strip()
            if clef_hint_x is not None:
                chx = float(clef_hint_x)
                tx0 = max(mx0, int(round(min(x_st - 9.0 * sp_s, chx - 4.5 * sp_s))))
                tx1 = min(mx1, int(round(max(x_st + 12.0 * sp_s, chx + 18.0 * sp_s))))
                mk_x = chx
            else:
                tx0 = max(mx0, int(round(x_st - 9.0 * sp_s)))
                tx1 = min(mx1, int(round(x_st + 14.0 * sp_s)))
                mk_x = x_st
            if tx1 <= tx0 + 16:
                tx0, tx1 = mx0, min(mx1, mx0 + int(round(22.0 * sp_s)))
            vy0 = max(0, int(round(y0_s - (7.2 if dir_s == "high" else 5.8) * sp_s)))
            vy1 = min(h_img, int(round(y1_s + (7.2 if dir_s == "low" else 5.0) * sp_s)))
            mk_rel = (mk_x - float(tx0)) / max(1.0, float(tx1 - tx0))
            if clef_hint_cl:
                lbl_dir = f"Extreme {dir_s.upper()} -> Check Mid-Bar {clef_hint_cl} Clef!"
            else:
                lbl_dir = "Extreme LOW -> Check F4 Clef / 8vb" if dir_s == "low" else "Extreme HIGH -> Check G2/C4 Clef / 8va"
            tiles_spec.append((f"M{gm} S{st_i} ({cur_cl}) {lbl_dir}", img_rgb[vy0:vy1, tx0:tx1], sp_s, mk_rel))

        elif kind == "beam_count":
            sub_types = {"eighth", "16th", "32nd", "64th"}
            target_st = req.get("staff")
            cand_ancs = [
                a for a in (anchors_bar or [])
                if isinstance(a, dict)
                and str(a.get("kind") or "note") == "note"
                and not a.get("chord")
                and not a.get("grace")
                and str(a.get("type_draft") or "").lower() in sub_types
                and (target_st is None or int(a.get("staff") or 1) == int(target_st))
            ]
            cand_ancs.sort(key=lambda a: (int(a.get("staff") or 1), int(a.get("voice") or 1), float(a.get("cx_clean") or 0.0)))
            # Group contiguous beamed runs
            runs_b: list[list[dict[str, Any]]] = []
            cur_r: list[dict[str, Any]] = []
            for a in cand_ancs:
                if (
                    cur_r
                    and int(cur_r[-1].get("staff") or 1) == int(a.get("staff") or 1)
                    and int(cur_r[-1].get("voice") or 1) == int(a.get("voice") or 1)
                    and 0.45 * sp_s <= (float(a.get("cx_clean") or 0.0) - float(cur_r[-1].get("cx_clean") or 0.0)) <= 3.2 * sp_s
                ):
                    cur_r.append(a)
                else:
                    if len(cur_r) >= 2:
                        runs_b.append(cur_r)
                    cur_r = [a]
            if len(cur_r) >= 2:
                runs_b.append(cur_r)

            scored_runs: list[tuple[int, float, list[dict[str, Any]], float, str]] = []
            for r_b in runs_b:
                st_r = int(r_b[0].get("staff") or 1)
                sm_r = sm_by_st.get(st_r) or default_sm
                sp_r = max(5.0, float(sm_r.get("sp") or sp_s))
                y0_r = float(sm_r.get("y0_clean") or y0_s)
                y1_r = float(sm_r.get("y1_clean") or y1_s)
                h_sp, b_side = _measure_beam_stack_sp(r_b[0], r_b[1], y0_r, y1_r, sp_r)
                td_0 = str(r_b[0].get("type_draft") or "16th").lower()
                # Prioritize suspected beam-count mismatch (e.g. 16th with thick >=1.38sp stack -> likely 3-beam 32nd!)
                prio = 0
                if td_0 == "16th" and h_sp >= 1.38:
                    prio = 3
                elif td_0 == "eighth" and h_sp >= 0.85:
                    prio = 3
                elif td_0 == "32nd" and 0.3 <= h_sp <= 1.15:
                    prio = 2
                else:
                    prio = 1
                scored_runs.append((prio, h_sp, r_b, sp_r, b_side))
            scored_runs.sort(key=lambda t: (-t[0], -t[1], float(t[2][0].get("cx_clean") or 0.0)))

            # Pack up to 2 suspect beam-group crops (each spanning 1-2 neighboring groups for clean comparison)
            picked_xs: list[tuple[float, float]] = []
            for prio, h_sp, r_b, sp_r, b_side in scored_runs:
                if len(tiles_spec) >= 3:
                    break
                st_r = int(r_b[0].get("staff") or 1)
                sm_r = sm_by_st.get(st_r) or default_sm
                y0_r = float(sm_r.get("y0_clean") or y0_s)
                y1_r = float(sm_r.get("y1_clean") or y1_s)
                rx0 = float(r_b[0].get("cx_clean") or mx0)
                rx1 = float(r_b[-1].get("cx_clean") or mx1)
                if any(not (rx1 < px0 - 2.0 * sp_r or rx0 > px1 + 2.0 * sp_r) for px0, px1 in picked_xs):
                    continue
                picked_xs.append((rx0, rx1))
                tx0 = max(mx0, int(round(rx0 - 3.5 * sp_r)))
                tx1 = min(mx1, int(round(rx1 + 3.5 * sp_r)))
                vy0 = max(0, int(round(y0_r - 6.2 * sp_r)))
                vy1 = min(h_img, int(round(y1_r + 4.8 * sp_r)))
                aid0, aid1 = r_b[0].get("anchor_id"), r_b[-1].get("anchor_id")
                td_0 = str(r_b[0].get("type_draft") or "")
                clue_zh = ""
                clue_en = ""
                if td_0 == "16th" and h_sp >= 1.38:
                    clue_zh = f"杠厚{h_sp:.2f}sp疑似3杠(32nd)"
                    clue_en = f"thick={h_sp:.1f}sp(3-beam 32nd?)"
                elif td_0 == "eighth" and h_sp >= 0.85:
                    clue_zh = f"杠厚{h_sp:.2f}sp疑似2+杠(16th/32nd)"
                    clue_en = f"thick={h_sp:.1f}sp(2+ beams?)"
                elif h_sp > 0:
                    clue_zh = f"杠厚{h_sp:.2f}sp"
                    clue_en = f"thick={h_sp:.1f}sp"
                tag_id = f"#{aid0}-#{aid1}" if (aid0 and aid1) else ""
                lbl_b = f"M{gm} S{st_r} {tag_id} draft={td_0} {clue_en} | Count beams: 1=8th 2=16th 3=32nd".strip()
                if clue_zh:
                    beam_clues_out.append(f"M{gm} S{st_r} {tag_id}(底稿={td_0}, {clue_zh})")
                tiles_spec.append((lbl_b, img_rgb[vy0:vy1, tx0:tx1], sp_r, None))

    if not tiles_spec:
        return None

    out_path.parent.mkdir(parents=True, exist_ok=True)
    f_title = _load_font(15)
    f_sub = _load_font(13)
    header_h = 30
    row_hdr = 22
    gap = 8
    max_tile_w = max(240, int(target_max_width) - 20)
    # Pack narrow beam tiles side-by-side in pairs so every tile keeps huge 2.5x-4.0x magnification inside <=920x920!
    row_groups: list[list[tuple[str, np.ndarray, float, float | None]]] = []
    idx_ts = 0
    while idx_ts < len(tiles_spec):
        cur_t = tiles_spec[idx_ts]
        if (
            idx_ts + 1 < len(tiles_spec)
            and cur_t[3] is None
            and tiles_spec[idx_ts + 1][3] is None
            and cur_t[1].shape[1] <= 180
            and tiles_spec[idx_ts + 1][1].shape[1] <= 180
        ):
            row_groups.append([cur_t, tiles_spec[idx_ts + 1]])
            idx_ts += 2
        else:
            row_groups.append([cur_t])
            idx_ts += 1

    n_rows = len(row_groups)
    avail_h = max(160, int(target_max_height) - header_h - n_rows * (row_hdr + gap) - 8)
    per_row_max_h = max(160, avail_h // max(1, n_rows))

    rendered_rows: list[list[tuple[str, Image.Image, float]]] = []
    min_sp_out = 999.0
    for rg in row_groups:
        n_cols = len(rg)
        col_max_w = (max_tile_w - (n_cols - 1) * 12) // max(1, n_cols)
        r_out: list[tuple[str, Image.Image, float]] = []
        for lbl, crop_rgb, sp_r, mk_rel in rg:
            ch, cw = crop_rgb.shape[:2]
            sc = min(4.2, float(col_max_w) / max(1.0, float(cw)), float(per_row_max_h) / max(1.0, float(ch)))
            im_e = _enhance_crop(crop_rgb, sc)
            if mk_rel is not None and 0.02 <= mk_rel <= 0.98:
                d_m = ImageDraw.Draw(im_e)
                mx_px = int(round(mk_rel * im_e.width))
                for yy in range(2, im_e.height - 2, 8):
                    d_m.line([(mx_px, yy), (mx_px, min(im_e.height - 2, yy + 4))], fill=(234, 88, 12), width=2)
            sp_px = float(sp_r) * sc
            min_sp_out = min(min_sp_out, sp_px)
            short_lbl = lbl.split(" | ")[0] if n_cols > 1 else lbl
            r_out.append((f"{short_lbl} ({sc:.1f}x, sp={sp_px:.0f}px)", im_e, sp_px))
        rendered_rows.append(r_out)

    row_widths = [sum(t[1].width for t in rr) + max(0, len(rr) - 1) * 12 for rr in rendered_rows]
    canvas_w = min(int(target_max_width), max(520, max(row_widths) + 20))
    canvas_h = header_h + sum(row_hdr + max(t[1].height for t in rr) + gap for rr in rendered_rows) + 6
    canvas = Image.new("RGB", (canvas_w, canvas_h), (245, 247, 250))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, canvas_w, header_h], fill=(124, 45, 18))
    draw.text((10, 6), f"Specialist 4x Zoom: M{gm} - Verify Clef/8va & Beam Count (1=8th 2=16th 3=32nd)", fill=(255, 255, 255), font=f_title)
    cur_y = header_h + 4
    for rr in rendered_rows:
        n_cols = len(rr)
        rh = max(t[1].height for t in rr)
        col_slot_w = (canvas_w - 16 - (n_cols - 1) * 8) // max(1, n_cols)
        for ci, (lbl_txt, t_im, _) in enumerate(rr):
            sx0 = 8 + ci * (col_slot_w + 8)
            sx1 = sx0 + col_slot_w
            draw.rectangle([sx0, cur_y, sx1, cur_y + row_hdr], fill=(255, 247, 237))
            draw.text((sx0 + 6, cur_y + 3), lbl_txt[: (52 if n_cols > 1 else 108)], fill=(154, 52, 18), font=f_sub)
            px = sx0 + max(1, (col_slot_w - t_im.width) // 2)
            draw.rectangle([sx0, cur_y + row_hdr, sx1, cur_y + row_hdr + rh + 2], fill=(255, 255, 255), outline=(234, 88, 12))
            canvas.paste(t_im, (px, cur_y + row_hdr + 1))
        cur_y += row_hdr + rh + gap
    canvas.save(out_path, format="JPEG", quality=93, subsampling=0, optimize=True)
    return {
        "path": str(out_path),
        "width_px": canvas.width,
        "height_px": canvas.height,
        "rendered_sp": round(min_sp_out if min_sp_out < 900 else 0.0, 1),
        "tiles": sum(len(rr) for rr in rendered_rows),
        "beam_clues": beam_clues_out,
    }


def classify_curve_box_concavity(
    gray_arr: np.ndarray,
    x0_clean: float,
    y0_clean: float,
    x1_clean: float,
    y1_clean: float,
    sp: float,
) -> str:
    """Reuse Step 3's battle-tested `_classify_slur_concavity` (diagonal-chord detrended single-branch
    concavity detector) on a Copista `det_curve_box` in clean.png coordinates.
    Returns 'arch_up' (⌒ opens DOWN), 'bowl_down' (◡ opens UP), or ''."""
    if gray_arr is None or gray_arr.ndim != 2:
        return ""
    H, W = gray_arr.shape
    bx0 = max(0, int(round(x0_clean)) - 2)
    by0 = max(0, int(round(y0_clean)) - 2)
    bx1 = min(W, int(round(x1_clean)) + 3)
    by1 = min(H, int(round(y1_clean)) + 3)
    bw = bx1 - bx0
    bh = by1 - by0
    if bw < max(12, int(round(1.5 * sp))) or bh < 3:
        return ""
    try:
        import cv2
        from app.score_cropper import _classify_slur_concavity
    except Exception:
        return ""
    patch = gray_arr[by0:by1, bx0:bx1]
    dark = (patch < 180).astype(np.uint8)
    for use_close in (False, True):
        img_m = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((1, 5), np.uint8)) if use_close else dark
        n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(img_m, connectivity=8)
        if n_lbl <= 1:
            continue
        # Inspect candidate CCs widest-first so the primary slur/tie arc is classified
        cands = sorted(range(1, n_lbl), key=lambda i: int(stats[i, cv2.CC_STAT_WIDTH]), reverse=True)
        for cid in cands[:4]:
            cx = int(stats[cid, cv2.CC_STAT_LEFT])
            cy = int(stats[cid, cv2.CC_STAT_TOP])
            cw = int(stats[cid, cv2.CC_STAT_WIDTH])
            ch = int(stats[cid, cv2.CC_STAT_HEIGHT])
            area = int(stats[cid, cv2.CC_STAT_AREA])
            if cw < 0.45 * bw:
                break
            res = _classify_slur_concavity(lbls, cid, cx, cy, cw, ch, area, sp, relaxed=True)
            if res:
                return res
    return ""


def detect_corridor_text_for_job(job: Step4UnitJob) -> list[dict[str, Any]]:
    """Zero-cost local RapidOCR radar over the above-staff & below-staff corridors of `clean.png`.
    Detects printed playing techniques, tempos, mutes, bowing, divisi, and text trills (e.g. pizz.,
    arco, spicc., mit Dämpfer, cresc., dim., rasch, sehr rasch, div., unis., zu 2, tr) while masking
    out the 5-line notehead core and filtering dynamics/bar-numbers/footnotes/OCR junk."""
    if not job.clean_path or not Path(job.clean_path).is_file() or not job.staves:
        return []
    try:
        from app.score_text_ocr import _get_ocr
        ocr = _get_ocr()
        arr = np.asarray(Image.open(job.clean_path).convert("RGB"))
    except Exception:
        return []
    if arr.ndim != 3:
        return []
    H, W = arr.shape[:2]
    if W < 60 or H < 24:
        return []

    sp = max(6.0, float(sum(st.sp for st in job.staves) / max(1, len(job.staves))))
    y0_st = max(0, int(round(float(job.staves[0].y0) - float(job.clean_bbox_px[1]) - 0.35 * sp)))
    y1_st = min(H, int(round(float(job.staves[-1].y1) - float(job.clean_bbox_px[1]) + 0.35 * sp)))
    first_mx0 = (
        max(0.0, float(job.measure_boxes[0][0]) - float(job.clean_bbox_px[0]) - 1.5 * sp)
        if job.measure_boxes
        else 0.0
    )

    _PURE_DYN_SET = {
        "ppp", "pp", "p", "mp", "mf", "f", "ff", "fff", "ffff", "fp", "fz", "sf", "sfp", "sfz", "sffz", "rf", "rfz",
    }
    _FOOTNOTE_SUBS = ("edition", "peters", "pult", "copyright", "verlag", "breitkopf", "ricordi", "schott", "kalmus", "dover")
    _SHORT_MUSIC_RE = re.compile(
        r"^(?:\(?tr\.?\)?|a\s*2|a\s*3|zu\s*2|zu\s*3|m\.?d\.?|m\.?g\.?|r\.?h\.?|l\.?h\.?|8va|8vb|ped\.?|loco|div\.?|unis\.?|solo|tutti|arco|pizz\.?|marc\.?|dolce|cresc\.?|dim\.?|rit\.?|rall\.?|accel\.?|molto|poco|sub\.?|ten\.?|spicc\.?|sord\.?|get\.?)$",
        re.IGNORECASE,
    )
    _MUSIC_HINT_SUBS = (
        "pizz", "arco", "spicc", "sord", "dampf", "dämpf", "cresc", "decresc", "dim", "dolce", "espress",
        "cantab", "legat", "stacc", "marc", "tenut", "sosten", "tranq", "molto", "poco", "sempre", "simile",
        "subit", "div", "unis", "solo", "tutti", "sul ", "col ", "legno", "pont", "tasto", "harm", "gliss",
        "vibr", "trem", "senza", "con ", "mit ", "ohne ", "alle ", "immer", "halfte", "hälfte", "kurz",
        "rasch", "langsam", "schnell", "ruhig", "lebhaft", "bewegt", "zart", "breit", "sehr", "etwas",
        "allegro", "allegretto", "andante", "adagio", "largo", "lento", "moderato", "presto", "vivace",
        "maestoso", "grazioso", "tempo", "rit", "rall", "accel", "string", "mosso", "animato", "calando",
        "morendo", "smorz", "perdend", "pesante", "leggier", "brio", "fuoco", "muta", "loco", "ped", "8va", "8vb",
        "tr", "zu 2", "zu 3", "a 2", "get.", "m.d", "m.g", "vln", "fl",
    )

    # Scan ONLY non-empty above/below corridors (skips blank bands -> ~3-4x faster!)
    bands: list[tuple[str, int, int]] = []
    if y0_st >= max(12, int(round(1.4 * sp))):
        bands.append(("above", 0, y0_st))
    if H - y1_st >= max(12, int(round(1.4 * sp))):
        bands.append(("below", y1_st, H))

    hits: list[dict[str, Any]] = []
    for side, by0, by1 in bands:
        band_rgb = arr[by0:by1, :, :]
        # Quick ink check: skip completely blank corridor strips
        if float((band_rgb.mean(axis=2) < 185).mean()) < 0.004:
            continue
        # Pad 8px white border so RapidOCR text detector never clips edge letters
        pad = 8
        padded = np.full((band_rgb.shape[0] + 2 * pad, W, 3), 255, dtype=np.uint8)
        padded[pad : pad + band_rgb.shape[0], :, :] = band_rgb
        try:
            res, _ = ocr(padded)
        except Exception:
            continue
        for item in (res or []):
            if not item or len(item) < 3:
                continue
            box, raw_txt, score = item[0], str(item[1] or "").strip(), float(item[2] or 0.0)
            if score < 0.55 or not raw_txt:
                continue
            xs = [float(pt[0]) for pt in box]
            ys = [float(pt[1]) - pad + by0 for pt in box]
            cx = 0.5 * (min(xs) + max(xs))
            cy = 0.5 * (min(ys) + max(ys))
            # Ignore left-margin instrument labels outside first measure
            if cx < first_mx0:
                continue
            # Clean leading circled rehearsal digits/stars glued to tempo/technique (e.g. "④sehr rasch", "★★)get.arco")
            txt = re.sub(r"^[\s①-⑳★☆\*\#\(\)\.\,\-\—\:]+", "", raw_txt).strip()
            txt = re.sub(r"[\s\*\#\"]+$", "", txt).strip()
            if not txt:
                continue
            low = txt.lower().strip(" .()")
            if not low or low in _PURE_DYN_SET:
                continue
            if any(fn in low for fn in _FOOTNOTE_SUBS):
                continue
            # Strip trailing stray dynamic glued onto technique (e.g. "alle 3 mit Dampfer f")
            alpha_only = re.sub(r"[^a-zA-ZÀ-ÿ]", "", txt)
            is_trill_txt = bool(re.match(r"^\(?tr\.?\)?$", raw_txt.strip(), re.IGNORECASE))
            if not is_trill_txt:
                if _SHORT_MUSIC_RE.match(txt):
                    pass
                elif len(alpha_only) >= 4 and (
                    any(sub in low for sub in _MUSIC_HINT_SUBS)
                    or (score >= 0.85 and len(alpha_only) >= 5 and re.search(r"[aeiouyäöüàéèêîôù]", low))
                ):
                    pass
                else:
                    continue
            hits.append({
                "text": txt[:48],
                "is_trill": is_trill_txt,
                "side": side,
                "cx_clean": round(cx, 1),
                "cy_clean": round(cy, 1),
                "x0_clean": round(min(xs), 1),
                "x1_clean": round(max(xs), 1),
                "conf": round(score, 2),
            })

    hits.sort(key=lambda h: (h["cx_clean"], h["cy_clean"]))
    return hits


def render_workbuddy_spanner_plate(
    job: Step4UnitJob,
    out_dir: Path,
    *,
    target_max_width: int = 1080,
    target_max_height: int = 980,
    hairpins: list[dict[str, Any]] | None = None,
    dynamics: list[dict[str, Any]] | None = None,
    curves: list[dict[str, Any]] | None = None,
    words: list[dict[str, Any]] | None = None,
    octaves: list[dict[str, Any]] | None = None,
    note_ticks: list[tuple[float, int]] | None = None,
    rh_ticks: list[tuple[float, int]] | None = None,
    lh_ticks: list[tuple[float, int]] | None = None,
) -> dict[str, Any] | None:
    """Render ONE <=920x920px stacked half-system spanner & expression plate directly from Step 3's
    cleanly-separated `ghost` strip (with orange measure headers and full corridor padding).
    Splits wide systems along Step-3 barlines with 1-bar overlap so every cross-bar wedge, slur,
    8va bracket, pedal, and trill stays unbroken inside at least one row without router downscale."""
    src_path = Path(job.ghost_path) if getattr(job, "ghost_path", None) and Path(job.ghost_path).is_file() else Path(job.clean_path)
    if not src_path.is_file() or not job.measure_boxes:
        return None

    im = Image.open(src_path).convert("RGB")
    w_img, h_img = im.size
    n_m = len(job.measure_boxes)
    x0_page = float(job.clean_bbox_px[0])
    avg_sp = max(6.0, sum(st.sp for st in job.staves) / max(1, len(job.staves)))

    # Plan overlapping bar-index spans so every interior barline sits unbroken inside >=1 row
    spans: list[tuple[int, int]] = []
    if w_img <= target_max_width - 16 or n_m <= 2:
        spans = [(0, n_m - 1)]
    elif n_m <= 5:
        mid = n_m // 2
        spans = [(0, mid), (mid, n_m - 1)]
    else:
        # 3-bar windows advancing by 2 bars (1-bar overlap everywhere)
        i = 0
        while i < n_m:
            j = min(n_m - 1, i + 2)
            spans.append((i, j))
            if j >= n_m - 1:
                break
            i += 2

    out_dir.mkdir(parents=True, exist_ok=True)
    f_title = _load_font(15)
    f_sub = _load_font(13)
    header_h = 30
    row_hdr = 22
    gap = 8
    max_tile_w = max(240, int(target_max_width) - 20)
    avail_h = max(140, int(target_max_height) - header_h - len(spans) * (row_hdr + gap) - 8)
    per_row_max_h = max(120, avail_h // max(1, len(spans)))

    rows_rendered: list[tuple[str, Image.Image]] = []
    row_spans_gms: list[list[int]] = []
    for s_i, e_i in spans:
        gm_a = job.global_m_start + s_i
        gm_b = job.global_m_start + e_i
        pad_l = int(round(3.5 * avg_sp)) if s_i == 0 else int(round(1.0 * avg_sp))
        pad_r = int(round(1.2 * avg_sp))
        cx0 = max(0, int(round(job.measure_boxes[s_i][0] - x0_page)) - pad_l)
        cx1 = min(w_img, int(round(job.measure_boxes[e_i][1] - x0_page)) + pad_r)
        if cx1 <= cx0 + 20:
            continue
        crop = im.crop((cx0, 0, cx1, h_img))
        if hairpins or dynamics or curves or words or octaves or note_ticks:
            crop, _st_y0_g, _st_y1_g = _apply_corridor_focus_tint(crop, job)
            _y_off_g = 0.0
            if job.staves and _st_y0_g > 2:
                _clean_st_y0_g = float(job.staves[0].y0) - float(job.clean_bbox_px[1])
                _y_off_g = float(_st_y0_g) - _clean_st_y0_g
            crop = _draw_hairpin_overlays_on_crop(
                crop,
                hairpins,
                cx0=cx0,
                dynamics=dynamics,
                curves=curves,
                words=words,
                octaves=octaves,
                note_ticks=(None if (rh_ticks or lh_ticks) else note_ticks),
                staff_y0=_st_y0_g,
                staff_y1=_st_y1_g,
                y_offset=_y_off_g,
                sp=avg_sp,
            )
        cw, ch = crop.size
        sc = min(1.0, float(max_tile_w) / max(1.0, float(cw)), float(per_row_max_h) / max(1.0, float(ch)))
        nw = max(1, int(round(cw * sc)))
        nh = max(1, int(round(ch * sc)))
        tile = crop.resize((nw, nh), Image.Resampling.LANCZOS) if sc < 0.999 else crop
        if rh_ticks or lh_ticks:
            try:
                from app.step4_omr.vision_crops import render_r2_outer_ruler_on_crop

                tile = render_r2_outer_ruler_on_crop(
                    tile,
                    rh_ticks or [],
                    lh_ticks or [],
                    cx0=float(cx0),
                    scale=float(sc),
                )
            except Exception:
                pass
        rows_rendered.append((f"M{gm_a} - M{gm_b}  (ghost corridor + R2 0-based RH#/LH#, scale {sc:.2f}x)", tile))
        row_spans_gms.append(list(range(gm_a, gm_b + 1)))

    if not rows_rendered:
        return None

    canvas_w = min(int(target_max_width), max(t[1].width for t in rows_rendered) + 20)
    canvas_h = header_h + sum(row_hdr + t[1].height + gap for t in rows_rendered) + 6
    canvas = Image.new("RGB", (canvas_w, canvas_h), (245, 247, 250))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, canvas_w, header_h], fill=(20, 30, 48))
    inst_lbl = job.canonical_instrument or job.unit_key
    draw.text(
        (10, 6),
        f"Corridor Spanner {job.unit_key} ({inst_lbl}) (Amber D:dyn | Teal W:< | Mag W:> | Blue S/T:slur/tie | Grn O:8va)",
        fill=(255, 255, 255),
        font=f_title,
    )
    cur_y = header_h + 4
    for lbl_txt, tile in rows_rendered:
        draw.rectangle([8, cur_y, canvas_w - 8, cur_y + row_hdr], fill=(239, 246, 255))
        draw.text((14, cur_y + 3), lbl_txt, fill=(30, 64, 175), font=f_sub)
        cur_y += row_hdr
        px = max(9, (canvas_w - tile.width) // 2)
        draw.rectangle([8, cur_y, canvas_w - 8, cur_y + tile.height + 2], fill=(255, 255, 255), outline=(180, 195, 205))
        canvas.paste(tile, (px, cur_y + 1))
        cur_y += tile.height + gap

    out_p = out_dir / f"{job.unit_key}_spanner.jpg"
    canvas.save(out_p, format="JPEG", quality=92, subsampling=0, optimize=True)
    return {
        "unit_key": job.unit_key,
        "page_no": job.page_no,
        "system_idx": job.system_idx,
        "instrument": inst_lbl,
        "measures": list(range(job.global_m_start, job.global_m_end + 1)),
        "row_spans": row_spans_gms,
        "spanner_image_path": str(out_p),
        "width_px": canvas.width,
        "height_px": canvas.height,
    }


def _locate_corridor_staff_bounds(
    rgb: np.ndarray,
    job: Step4UnitJob,
    *,
    use_ghost: bool,
    dark_thr: int,
) -> tuple[np.ndarray, float, float, float, int, float]:
    """Single source of truth for corridor detectors & focus tint:
    filters colored ghost overlays & light-gray neighbor bleed, then locates exact
    (y0, y1) across all staves in `job.staves` via a joint multi-staff thin-ridge 5-line comb.
    Returns `(dark_u8, y0, y1, sp, y_start, best_sc)`."""
    H, W = rgb.shape[:2]
    sp = max(6.0, float(sum(st.sp for st in job.staves) / max(1, len(job.staves)))) if job.staves else 9.0
    r_c = rgb[:, :, 0].astype(np.int16)
    g_c = rgb[:, :, 1].astype(np.int16)
    b_c = rgb[:, :, 2].astype(np.int16)
    is_neutral = (np.abs(r_c - g_c) <= 22) & (np.abs(r_c - b_c) <= 22) & (np.abs(g_c - b_c) <= 22)
    arr = ((r_c + g_c + b_c) // 3).astype(np.uint8)
    dark = ((arr < int(dark_thr)) & is_neutral).astype(np.uint8)

    df = dark.astype(np.float32)
    r = max(2, min(4, int(round(0.32 * sp))))
    up = np.zeros_like(df)
    dn = np.zeros_like(df)
    up[r:] = df[:-r]
    dn[:-r] = df[r:]
    xa_s = max(0, int(0.05 * W))
    xb_s = max(xa_s + 10, int(0.95 * W))
    row_t = (df * (1.0 - 0.5 * (up + dn)))[:, xa_s:xb_s].mean(axis=1)
    y_start = 30 if use_ghost else 0
    span_h = float(job.staves[-1].y1 - job.staves[0].y0) if len(job.staves) >= 2 else 4.0 * sp
    comb_offsets: list[float] = []
    if job.staves:
        for st_c in job.staves:
            dy_s = float(st_c.y0 - job.staves[0].y0)
            sp_s = max(5.0, float(st_c.sp or sp))
            for k in range(5):
                comb_offsets.append(dy_s + k * sp_s)
    else:
        comb_offsets = [k * sp for k in range(5)]
    best_y0, best_sc = float(y_start), -1.0
    y_end_search = max(y_start + 1, int(H - span_h - 2))
    for yy in range(y_start, y_end_search):
        sc = sum(float(row_t[min(H - 1, int(round(yy + off)))]) for off in comb_offsets)
        if sc > best_sc:
            best_sc = sc
            best_y0 = float(yy)
    y0 = best_y0
    y1 = min(float(H - 2), y0 + span_h)
    return dark, y0, y1, sp, y_start, best_sc


def detect_corridor_hairpins_for_job(job: Step4UnitJob) -> list[dict[str, Any]]:
    """Zero-cost 2D connected-component + Hough-line-pair hairpin (< / >) detector in staff corridors.
    Runs directly on ghost.png (jet-black target staff + markings vs light-gray ghosted neighbors, fallback clean.png)
    so it works immediately on both fresh and cached runs. Returns candidate boxes in ghost/clean pixel coordinates."""
    try:
        import cv2
    except Exception:
        return []

    use_ghost = bool(getattr(job, "ghost_path", None) and Path(job.ghost_path).is_file())
    src_p = Path(job.ghost_path) if use_ghost else Path(job.clean_path)
    if not src_p.is_file() or not job.staves:
        return []
    try:
        rgb = np.asarray(Image.open(src_p).convert("RGB"), dtype=np.uint8)
    except Exception:
        return []
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        return []
    H, W = rgb.shape[:2]
    if W < 80 or H < 24:
        return []

    dark, y0, y1, sp, y_start, _ = _locate_corridor_staff_bounds(
        rgb, job, use_ghost=use_ghost, dark_thr=(135 if use_ghost else 178)
    )

    # Subtract ONLY tall vertical stems & thick >=6px beams, preserving 1-4px hairpin strokes intact
    v_k = max(6, int(round(0.68 * sp)))
    v_thick = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((v_k, 1), np.uint8))
    thin = cv2.subtract(dark, v_thick)

    corridors = [
        ("below", max(y_start, int(round(y1 + 0.45 * sp))), min(H, int(round(y1 + 10.5 * sp)))),
        ("above", max(y_start, int(round(y0 - 11.5 * sp))), max(y_start, int(round(y0 - 0.55 * sp)))),
    ]
    if len(job.staves) >= 2:
        for _si in range(len(job.staves) - 1):
            _mid_ya = int(round(y0 + float(job.staves[_si].y1 - job.staves[0].y0) + 0.60 * sp))
            _mid_yb = int(round(y0 + float(job.staves[_si + 1].y0 - job.staves[0].y0) - 0.60 * sp))
            if _mid_yb - _mid_ya >= max(12, int(round(1.8 * sp))):
                corridors.append(("between", max(y_start, _mid_ya), min(H, _mid_yb)))
    all_hits: list[dict[str, Any]] = []
    for side, ya, yb in corridors:
        if yb - ya < max(8, int(round(0.8 * sp))):
            continue
        sub = thin[ya:yb, :]
        sub_c = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, np.ones((1, 5), np.uint8))
        n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(sub_c, connectivity=8)
        found: list[dict[str, Any]] = []
        # Above-staff & inter-staff corridors have more slanted beams/slurs -> tighter straightness/ink gate
        _is_tight_side = side in ("above", "between")
        max_res = max(1.9, 0.21 * sp) if _is_tight_side else max(2.6, 0.30 * sp)
        if side == "between":
            max_med_ink = max(5.5, 0.56 * sp)
            min_w_side = max(110, int(round(12.0 * sp)))
        elif side == "above":
            max_med_ink = max(5.2, 0.58 * sp)
            min_w_side = max(38, int(round(4.2 * sp)))
        else:
            max_med_ink = max(7.0, 0.78 * sp)
            min_w_side = max(38, int(round(4.2 * sp)))

        # Method 1: Connected components of thin strokes
        for li in range(1, n_lbl):
            x, y, w, h, _area = stats[li]
            if w < min_w_side or h < max(4, int(round(0.45 * sp))) or h > int(round(6.5 * sp)):
                continue
            mask_p = (lbls[y : y + h, x : x + w] == li).astype(np.uint8)
            col_sum = mask_p.sum(axis=0)
            nz = np.where(col_sum > 0)[0]
            if len(nz) < 0.78 * w or float(np.median(col_sum[nz])) > max_med_ink:
                continue
            xs_q = np.linspace(0.06, 0.94, 7)
            spans, tops, bots = [], [], []
            ok_q = True
            for q in xs_q:
                ci = int(round(q * (w - 1)))
                ys_w = np.where(mask_p[:, max(0, ci - 3) : min(w, ci + 4)].any(axis=1))[0]
                if len(ys_w) == 0:
                    ok_q = False
                    break
                tops.append(float(ys_w[0]))
                bots.append(float(ys_w[-1]))
                spans.append(float(ys_w[-1] - ys_w[0]))
            if not ok_q:
                continue
            t_idx = np.arange(7, dtype=np.float64)
            s_top, i_top = np.polyfit(t_idx, tops, 1)
            s_bot, i_bot = np.polyfit(t_idx, bots, 1)
            if float(np.max(np.abs(np.array(tops) - (s_top * t_idx + i_top)))) > max_res:
                continue
            if float(np.max(np.abs(np.array(bots) - (s_bot * t_idx + i_bot)))) > max_res:
                continue
            span_diff = spans[-1] - spans[0]
            min_open = max(3.5, 0.40 * sp)
            narrow = min(spans[0], spans[-1])
            wide = max(spans[0], spans[-1])
            # Full-bar expressive hairpins (w >= 25*sp) can open up to ~4.5*sp while keeping aspect ratio >= 8:1
            max_wide = min(5.2 * sp, max(2.8 * sp, 0.12 * float(w)))
            if abs(span_diff) < min_open or narrow > max(6.0, 0.68 * sp) or wide > max_wide or wide < max(5.5, 0.60 * sp):
                continue
            wide_ci = int(round((0.82 if span_diff > 0 else 0.18) * (w - 1)))
            wide_col = mask_p[:, max(0, wide_ci - 4) : min(w, wide_ci + 5)]
            w_ys = np.where(wide_col.any(axis=1))[0]
            if len(w_ys) >= 4 and wide >= 7.0:
                mid_y = int(round(0.5 * (w_ys[0] + w_ys[-1])))
                if float(wide_col[max(0, mid_y - 1) : min(h, mid_y + 2), :].mean()) > 0.30:
                    continue
            # Allow gently slanted long hairpins (centerline slope <= 0.085 rad) while requiring genuine wedge divergence
            mid_step_max = max(0.95, 0.085 * (0.88 * float(w)) / 6.0)
            s_mid = 0.5 * (s_top + s_bot)
            if abs(s_mid) > mid_step_max:
                continue
            if span_diff > 0 and s_bot - s_top >= min_open / 7.0:
                wtype = "crescendo"
            elif span_diff < 0 and s_top - s_bot >= min_open / 7.0:
                wtype = "diminuendo"
            else:
                continue
            found.append({
                "side": side,
                "type": wtype,
                "x0": int(x),
                "y0": int(ya + y),
                "x1": int(x + w),
                "y1": int(ya + y + h),
                "staff_y0_src": round(float(y0), 1),
                "score": float(w) * 1.2,
                "source": "pixel_2d",
            })

        # Method 2: HoughLinesP pair matcher for unjoined/faint arms (skip on inter-staff 'between' to avoid pairing cross-staff beams!)
        lines = None
        if side != "between":
            lines = cv2.HoughLinesP(
                sub_c * 255,
                1,
                np.pi / 360.0,
                threshold=max(22, int(round(2.6 * sp))),
                minLineLength=max(32, int(round(3.6 * sp))),
                maxLineGap=max(12, int(round(1.5 * sp))),
            )
        segs: list[tuple[int, int, int, int, float]] = []
        if lines is not None:
            for row in lines.reshape(-1, 4):
                lx1, ly1, lx2, ly2 = int(row[0]), int(row[1]), int(row[2]), int(row[3])
                if lx2 < lx1:
                    lx1, ly1, lx2, ly2 = lx2, ly2, lx1, ly1
                dx = lx2 - lx1
                if dx < max(32, int(round(3.6 * sp))):
                    continue
                sl = (ly2 - ly1) / float(dx)
                if abs(sl) <= 0.15:
                    segs.append((lx1, ly1, lx2, ly2, sl))
        for i in range(len(segs)):
            ax1, ay1, ax2, ay2, asl = segs[i]
            for j in range(i + 1, len(segs)):
                bx1, by1, bx2, by2, bsl = segs[j]
                ov_l = max(ax1, bx1)
                ov_r = min(ax2, bx2)
                min_w = min(ax2 - ax1, bx2 - bx1)
                hx0 = min(ax1, bx1)
                hx1 = max(ax2, bx2)
                union_w = max(1, hx1 - hx0)
                if ov_r - ov_l < max(28, 0.50 * min_w) or min_w < 0.35 * union_w:
                    continue
                # Extrapolate both arms across the full union span [hx0, hx1] so a broken/interrupted arm still closes cleanly
                ya_l = ay1 + asl * (hx0 - ax1)
                ya_r = ay1 + asl * (hx1 - ax1)
                yb_l = by1 + bsl * (hx0 - bx1)
                yb_r = by1 + bsl * (hx1 - bx1)
                d_l = abs(ya_l - yb_l)
                d_r = abs(ya_r - yb_r)
                # Reject lines that cross deep inside the union span
                _ya_in_l = ay1 + asl * ((hx0 + 0.12 * union_w) - ax1)
                _yb_in_l = by1 + bsl * ((hx0 + 0.12 * union_w) - bx1)
                _ya_in_r = ay1 + asl * ((hx1 - 0.12 * union_w) - ax1)
                _yb_in_r = by1 + bsl * ((hx1 - 0.12 * union_w) - bx1)
                if (_ya_in_l - _yb_in_l) * (_ya_in_r - _yb_in_r) < -2.0:
                    continue
                narrow = min(d_l, d_r)
                wide = max(d_l, d_r)
                max_wide_h = min(5.2 * sp, max(2.8 * sp, 0.12 * float(union_w)))
                if narrow <= max(5.5, 0.62 * sp) and max(5.5, 0.60 * sp) <= wide <= max_wide_h and (wide - narrow) >= max(3.5, 0.40 * sp):
                    if d_r > d_l:
                        wtype = "crescendo"
                        top_sl, bot_sl = (asl, bsl) if ya_r < yb_r else (bsl, asl)
                        if not (abs(0.5 * (top_sl + bot_sl)) <= 0.085 and (bot_sl - top_sl) >= 0.008):
                            continue
                    else:
                        wtype = "diminuendo"
                        top_sl, bot_sl = (asl, bsl) if ya_l < yb_l else (bsl, asl)
                        if not (abs(0.5 * (top_sl + bot_sl)) <= 0.085 and (top_sl - bot_sl) >= 0.008):
                            continue
                    hy0 = int(round(min(ya_l, ya_r, yb_l, yb_r)))
                    hy1 = int(round(max(ya_l, ya_r, yb_l, yb_r)))
                    cx_w = int(round(hx1 - 0.18 * union_w)) if wtype == "crescendo" else int(round(hx0 + 0.18 * union_w))
                    ymid_w = int(round(0.5 * ((ya_r + yb_r) if wtype == "crescendo" else (ya_l + yb_l))))
                    if wide >= 7.0 and float(sub[max(0, ymid_w - 1) : min(sub.shape[0], ymid_w + 2), max(0, cx_w - 5) : min(sub.shape[1], cx_w + 6)].mean()) > 0.28:
                        continue
                    found.append({
                        "side": side,
                        "type": wtype,
                        "x0": hx0,
                        "y0": int(ya + max(0, hy0)),
                        "x1": hx1,
                        "y1": int(ya + min(sub.shape[0] - 1, hy1)),
                        "staff_y0_src": round(float(y0), 1),
                        "score": float(hx1 - hx0),
                        "source": "pixel_2d",
                    })

        # 1D X-overlap NMS on same side
        found.sort(key=lambda b: b["score"], reverse=True)
        kept: list[dict[str, Any]] = []
        for fb in found:
            dup = False
            for kb in kept:
                ov = min(fb["x1"], kb["x1"]) - max(fb["x0"], kb["x0"])
                mw = min(fb["x1"] - fb["x0"], kb["x1"] - kb["x0"])
                if ov >= 0.40 * max(1, mw):
                    dup = True
                    break
            if not dup:
                kept.append(fb)
        kept.sort(key=lambda b: b["x0"])
        all_hits.extend(kept)

    all_hits.sort(key=lambda b: (b["x0"], b["y0"]))
    return all_hits


def detect_corridor_octave_lines_for_job(job: Step4UnitJob) -> list[dict[str, Any]]:
    """Zero-cost horizontal dashed-bracket detector for engraved 8va (above staff -> shift_type='down')
    and 8vb (below staff -> shift_type='up') lines in upper/lower corridors.
    Requires >=4 tight collinear horizontal dashes + nearby '8' glyph or terminal hook so cresc./dim.
    widely spaced dashes and text never false-positive."""
    try:
        import cv2
    except Exception:
        return []

    use_ghost = bool(getattr(job, "ghost_path", None) and Path(job.ghost_path).is_file())
    src_p = Path(job.ghost_path) if use_ghost else Path(job.clean_path)
    if not src_p.is_file() or not job.staves:
        return []
    try:
        rgb = np.asarray(Image.open(src_p).convert("RGB"), dtype=np.uint8)
    except Exception:
        return []
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        return []
    H, W = rgb.shape[:2]
    if W < 80 or H < 24:
        return []

    dark, y0, y1, sp, y_start, _ = _locate_corridor_staff_bounds(
        rgb, job, use_ghost=use_ghost, dark_thr=(118 if use_ghost else 178)
    )

    corridors = [
        ("above", "down", max(y_start, int(round(y0 - 11.5 * sp))), max(y_start, int(round(y0 - 1.1 * sp)))),
        ("below", "up", min(H, int(round(y1 + 1.1 * sp))), min(H, int(round(y1 + 10.5 * sp)))),
    ]
    hits: list[dict[str, Any]] = []
    for side, shift_type, ya, yb in corridors:
        if yb - ya < max(8, int(round(1.0 * sp))):
            continue
        sub = dark[ya:yb, :]
        n_lbl, _lbls, stats, _ = cv2.connectedComponentsWithStats(sub, connectivity=8)
        dashes: list[tuple[int, int, int, int, float]] = []  # (x0, y0, x1, y1, cy)
        all_ccs: list[tuple[int, int, int, int, int]] = []  # (x0, y0, x1, y1, area)
        for li in range(1, n_lbl):
            x, y, w, h, area = stats[li]
            all_ccs.append((int(x), int(y), int(x + w), int(y + h), int(area)))
            # Engraved octave dash: short thin horizontal/gently-slanted bar (width 0.30..2.2 sp, height 1..0.52 sp, aspect >= 1.45)
            if (
                max(3, int(round(0.30 * sp))) <= w <= max(16, int(round(2.2 * sp)))
                and 1 <= h <= max(5, int(round(0.52 * sp)))
                and (w / float(max(1, h))) >= 1.45
                and (area / float(max(1, w * h))) >= 0.42
            ):
                dashes.append((int(x), int(y), int(x + w), int(y + h), float(y) + 0.5 * float(h)))
        if len(dashes) < 4:
            continue

        # Group dashes into collinear chains (supports horizontal and gently-slanted engraved 8---- lines)
        dashes.sort(key=lambda d: (d[0], d[4]))
        used = [False] * len(dashes)
        for i in range(len(dashes)):
            if used[i]:
                continue
            chain = [dashes[i]]
            used[i] = True
            last_x1 = dashes[i][2]
            for j in range(i + 1, len(dashes)):
                if used[j]:
                    continue
                dx_g = dashes[j][0] - last_x1
                if dx_g > max(14, int(round(1.65 * sp))):
                    break
                if dx_g < max(1, int(round(0.15 * sp))):
                    continue
                if len(chain) >= 2:
                    _dx_step = max(1.0, (chain[-1][0] + chain[-1][2]) * 0.5 - (chain[max(0, len(chain) - 4)][0] + chain[max(0, len(chain) - 4)][2]) * 0.5)
                    _dy_step = chain[-1][4] - chain[max(0, len(chain) - 4)][4]
                    _loc_sl = max(-0.32, min(0.32, _dy_step / _dx_step))
                    _pred_cy = chain[-1][4] + _loc_sl * (((dashes[j][0] + dashes[j][2]) * 0.5) - ((chain[-1][0] + chain[-1][2]) * 0.5))
                else:
                    _pred_cy = chain[-1][4]
                if abs(dashes[j][4] - _pred_cy) <= max(3.6, 0.36 * sp):
                    chain.append(dashes[j])
                    used[j] = True
                    last_x1 = dashes[j][2]

            if len(chain) < 4:
                continue
            cx0 = chain[0][0]
            cx1 = chain[-1][2]
            span_w = cx1 - cx0
            if span_w < max(45, int(round(6.0 * sp))):
                continue
            cxs_arr = np.array([0.5 * (c[0] + c[2]) for c in chain], dtype=np.float64)
            cys_arr = np.array([c[4] for c in chain], dtype=np.float64)
            s_cy, i_cy = np.polyfit(cxs_arr, cys_arr, 1)
            max_lin_res = float(np.max(np.abs(cys_arr - (s_cy * cxs_arr + i_cy))))
            if max_lin_res > max(2.8, 0.28 * sp):
                continue
            gaps = [chain[k + 1][0] - chain[k][2] for k in range(len(chain) - 1)]
            med_gap = float(np.median(gaps))
            # Tight dense dashes (distinct from widely-spaced cresc. - - - lines!)
            if med_gap > max(12.0, 1.35 * sp) or max(gaps) > max(18.0, 2.2 * max(3.0, med_gap)):
                continue

            # Check for printed '8' / merged '8-' right before chain[0] (LEFT cy) and/or vertical end-hook at chain[-1] (RIGHT cy)
            left_cy = float(chain[0][4])
            right_cy = float(chain[-1][4])
            has_digit_8 = False
            digit_x0 = cx0
            for ax0, ay0, ax1, ay1, _aa in all_ccs:
                aw = ax1 - ax0
                ah = ay1 - ay0
                acy = 0.5 * (ay0 + ay1)
                if (
                    0.75 * sp <= ah <= 2.8 * sp
                    and 0.35 * sp <= aw <= 3.6 * sp
                    and -1.2 * sp <= (cx0 - ax1) <= 2.8 * sp
                    and abs(acy - left_cy) <= 1.2 * sp
                ):
                    has_digit_8 = True
                    digit_x0 = min(digit_x0, ax0)
            has_hook = False
            for ax0, ay0, ax1, ay1, _aa in all_ccs:
                aw = ax1 - ax0
                ah = ay1 - ay0
                if (
                    0.45 * sp <= ah <= 2.2 * sp
                    and aw <= max(5, int(round(0.65 * sp)))
                    and -0.6 * sp <= (ax0 - cx1) <= 1.6 * sp
                    and abs(0.5 * (ay0 + ay1) - right_cy) <= 1.6 * sp
                ):
                    has_hook = True
                    cx1 = max(cx1, ax1)
            # Slope gate: horizontal chains <= 0.025; slanted 8---- chains (e.g. Ravel M2) allowed up to 0.30
            # ONLY when firmly anchored on the left by a printed '8' glyph and tight linear residual!
            if abs(float(s_cy)) > 0.025:
                if not (has_digit_8 and abs(float(s_cy)) <= 0.30 and max_lin_res <= max(2.2, 0.22 * sp) and len(chain) >= 6):
                    continue
            # Also accept unmistakable full/half-system continuation 8va dashed lines (>=20 tight collinear dashes
            # spanning >=45% of system width) even when '8-' merges oddly or continues past right barline with no hook!
            is_long_cont = (
                side == "above"
                and abs(float(s_cy)) <= 0.025
                and len(chain) >= 20
                and span_w >= 0.45 * float(W)
                and med_gap <= max(7.0, 0.78 * sp)
            )
            if not (has_digit_8 or has_hook or is_long_cont):
                continue

            by0 = max(0, int(round(min(c[1] for c in chain) - 0.8 * sp)))
            by1 = min(sub.shape[0] - 1, int(round(max(c[3] for c in chain) + 0.9 * sp)))
            hits.append({
                "side": side,
                "shift_type": shift_type,
                "label": "8va" if shift_type == "down" else "8vb",
                "size": 8,
                "x0": int(digit_x0),
                "y0": int(ya + by0),
                "x1": int(cx1),
                "y1": int(ya + by1),
                "staff_y0_src": round(float(y0), 1),
                "dashes": len(chain),
                "has_digit_8": has_digit_8,
                "has_hook": has_hook,
            })

    hits.sort(key=lambda b: (b["x0"], b["y0"]))
    return hits


def _apply_corridor_focus_tint(
    crop_im: Image.Image,
    job: Step4UnitJob,
) -> tuple[Image.Image, float, float]:
    """Softly fade ONLY the busy 5-line notehead core of a ghost.png crop (~50% toward white)
    while keeping the above-staff and below-staff expression corridors (pp/mp/dim./</>) at 100%
    jet-black contrast, so weak models spot dynamics and hairpins immediately."""
    arr_u8 = np.asarray(crop_im, dtype=np.uint8)
    if arr_u8.ndim != 3 or arr_u8.shape[2] < 3:
        return crop_im, 0.0, float(crop_im.height)
    H = arr_u8.shape[0]
    use_ghost = bool(getattr(job, "ghost_path", None) and Path(job.ghost_path).is_file())
    _, y0, y1, sp, y_start, best_sc = _locate_corridor_staff_bounds(
        arr_u8, job, use_ghost=use_ghost, dark_thr=(135 if use_ghost else 168)
    )
    if best_sc > 0.08 * max(1, len(job.staves)):
        band_y0 = max(y_start, int(round(y0 - 0.15 * sp)))
        band_y1 = min(H, int(round(y1 + 0.15 * sp)))
        if band_y1 > band_y0 + 4:
            # Blend ONLY the 5-line notehead core 50% toward white; leave corridors 100% pure black!
            out_arr = arr_u8.astype(np.float32)
            out_arr[band_y0:band_y1, :, :] = out_arr[band_y0:band_y1, :, :] * 0.50 + 255.0 * 0.50
            return Image.fromarray(np.clip(out_arr, 0, 255).astype(np.uint8)), y0, y1
    return crop_im, y0, y1


def _draw_hairpin_overlays_on_crop(
    crop_im: Image.Image,
    hairpins: list[dict[str, Any]] | None,
    *,
    cx0: int,
    dynamics: list[dict[str, Any]] | None = None,
    curves: list[dict[str, Any]] | None = None,
    words: list[dict[str, Any]] | None = None,
    octaves: list[dict[str, Any]] | None = None,
    note_ticks: list[tuple[float, int]] | None = None,
    staff_y0: float = 0.0,
    staff_y1: float = 0.0,
    y_offset: float = 0.0,
    sp: float = 9.0,
) -> Image.Image:
    """Draw crisp colored candidate boxes + W#:< / W#:> hairpin badges, Amber D#:pp dynamic
    badges, Royal Blue S#:slur / Indigo T#:tie curve boxes, Emerald O#:8va octave boxes,
    Purple X#:text tags, and green ticks."""
    if not hairpins and not dynamics and not curves and not words and not octaves and not note_ticks:
        return crop_im
    im = crop_im.copy()
    draw = ImageDraw.Draw(im)
    f_badge = _load_font(12)
    f_tick = _load_font(10)
    cw, ch = im.size

    # 1. Subtle green note-index ticks along bottom of target staff for effortless start_idx/stop_idx alignment
    if note_ticks and staff_y1 > 4:
        ty_tick = min(ch - 12, max(2, int(round(staff_y1 + 1))))
        last_tx = -999
        for tx_raw, n_idx in note_ticks:
            tx = int(round(float(tx_raw) - cx0))
            if tx < 4 or tx > cw - 14 or (tx - last_tx) < 22:
                continue
            draw.line([(tx, max(1, ty_tick - 3)), (tx, ty_tick + 1)], fill=(22, 163, 74), width=1)
            draw.text((tx + 1, ty_tick - 1), str(n_idx), fill=(21, 128, 61), font=f_tick)
            last_tx = tx

    # 1b. Royal Blue (S#:slur) / Indigo (T#:tie) Copista curve candidate boxes
    for cv in (curves or []):
        bx0 = int(round(float(cv.get("x0_clean", 0)) - cx0))
        bx1 = int(round(float(cv.get("x1_clean", 0)) - cx0))
        if bx1 <= 4 or bx0 >= cw - 4:
            continue
        bx0 = max(1, bx0)
        bx1 = min(cw - 2, bx1)
        by0 = max(1, int(round(float(cv.get("y0_clean", 0)) + y_offset)) - 2)
        by1 = min(ch - 2, int(round(float(cv.get("y1_clean", 0)) + y_offset)) + 2)
        if by1 <= by0 + 2:
            continue
        is_tie = str(cv.get("kind") or "slur").lower() == "tie"
        col = (79, 70, 229) if is_tie else (37, 99, 235)  # Indigo for tie, Royal Blue for slur
        cid = str(cv.get("id") or ("T" if is_tie else "S"))
        for xx in range(bx0, bx1, 8):
            x_end = min(bx1, xx + 4)
            draw.line([(xx, by0), (x_end, by0)], fill=col, width=1)
            draw.line([(xx, by1), (x_end, by1)], fill=col, width=1)
        draw.line([(bx0, by0), (bx0, by1)], fill=col, width=1)
        draw.line([(bx1, by0), (bx1, by1)], fill=col, width=1)
        tw = max(20, len(cid) * 7 + 4)
        ly0 = max(1, by0 - 13) if by0 >= 14 else min(ch - 14, by1 + 1)
        lx0 = min(cw - tw - 2, max(1, bx0))
        draw.rectangle([lx0, ly0, min(cw - 2, lx0 + tw), min(ch - 2, ly0 + 13)], fill=col)
        draw.text((lx0 + 2, ly0 + 1), cid, fill=(255, 255, 255), font=f_tick)

    # 2. Teal (<) and Magenta (>) hairpin boxes
    for hp in (hairpins or []):
        bx0 = int(round(float(hp.get("x0", 0)) - cx0))
        bx1 = int(round(float(hp.get("x1", 0)) - cx0))
        if bx1 <= 4 or bx0 >= cw - 4:
            continue
        bx0 = max(1, bx0)
        bx1 = min(cw - 2, bx1)
        raw_y0 = int(round(float(hp.get("y0", 0))))
        raw_y1 = int(round(float(hp.get("y1", 0))))
        if raw_y0 < 0 or raw_y1 <= raw_y0:
            by0 = max(1, int(round((staff_y1 if staff_y1 > 4 else ch * 0.6) + 1.7 * sp)))
            by1 = min(ch - 2, int(round(by0 + 2.0 * sp)))
        else:
            by0 = max(1, raw_y0 - 3)
            by1 = min(ch - 2, raw_y1 + 3)
        if by1 <= by0 + 2:
            continue
        wtype = str(hp.get("type") or "crescendo").lower()
        is_cresc = (wtype == "crescendo")
        col = (13, 148, 136) if is_cresc else (192, 38, 211)  # Teal for < crescendo, Magenta for > diminuendo
        sym = "<" if is_cresc else ">"
        wid = str(hp.get("id") or "W")
        step = 10
        for xx in range(bx0, bx1, step):
            x_end = min(bx1, xx + 6)
            draw.line([(xx, by0), (x_end, by0)], fill=col, width=2)
            draw.line([(xx, by1), (x_end, by1)], fill=col, width=2)
        draw.line([(bx0, by0), (bx0, by1)], fill=col, width=2)
        draw.line([(bx1, by0), (bx1, by1)], fill=col, width=2)
        lbl = f"{wid}:{sym}"
        tw = max(28, len(lbl) * 8)
        ly0 = max(1, by0 - 15) if by0 >= 16 else min(ch - 15, by1 + 1)
        draw.rectangle([bx0, ly0, min(cw - 2, bx0 + tw), min(ch - 2, ly0 + 14)], fill=col)
        draw.text((bx0 + 3, ly0 + 1), lbl, fill=(255, 255, 255), font=f_badge)

    # 3. Amber D#:pp dynamic candidate tags
    for dn in (dynamics or []):
        dx = int(round(float(dn.get("cx_clean", 0)) - cx0))
        if dx < 2 or dx > cw - 8:
            continue
        did = str(dn.get("id") or "D")
        dval = str(dn.get("value") or "")
        lbl = f"{did}:{dval}"
        tw = max(32, len(lbl) * 7 + 6)
        bx0 = max(1, min(cw - tw - 2, dx - tw // 2))
        by0 = min(ch - 16, max(2, int(round((staff_y1 if staff_y1 > 4 else ch * 0.65) + 0.35 * sp))))
        # Place amber tag neatly along the faded bottom staff edge right above the printed dynamic (never covers pp/mp!)
        tag_y = max(2, min(ch - 15, int(round((staff_y1 if staff_y1 > 20 else ch * 0.5) - 14))))
        draw.rectangle([bx0, tag_y, min(cw - 2, bx0 + tw), min(ch - 2, tag_y + 14)], fill=(217, 119, 6))
        draw.text((bx0 + 3, tag_y + 1), lbl, fill=(255, 255, 255), font=f_badge)

    # 4. Purple X#:text playing-technique / tempo candidate tags (placed neatly along the faded staff core edge so printed words stay 100% uncovered!)
    for wd in (words or []):
        wx = int(round(float(wd.get("cx_clean", 0)) - cx0))
        if wx < 2 or wx > cw - 8:
            continue
        xid = str(wd.get("id") or "X")
        wtxt = str(wd.get("text") or "").strip()
        short_t = (wtxt[:14] + "..") if len(wtxt) > 16 else wtxt
        lbl = f"{xid}:{short_t}"
        tw = max(34, len(lbl) * 6 + 6)
        bx0 = max(1, min(cw - tw - 2, wx - tw // 2))
        if str(wd.get("side") or "above") == "above" and staff_y0 > 10:
            # Sit just inside the faded top staff line so printed text above staff stays crystal clear
            tag_y = max(2, min(ch - 15, int(round(staff_y0 + 1))))
        else:
            tag_y = max(2, min(ch - 15, int(round((staff_y1 if staff_y1 > 20 else ch * 0.5) - 14))))
        draw.rectangle([bx0, tag_y, min(cw - 2, bx0 + tw), min(ch - 2, tag_y + 13)], fill=(126, 34, 206))
        draw.text((bx0 + 2, tag_y + 1), lbl, fill=(255, 255, 255), font=f_tick)

    # 5. Emerald O#:8va / O#:8vb dashed octave-bracket candidate boxes
    for oc in (octaves or []):
        bx0 = int(round(float(oc.get("x0", 0)) - cx0))
        bx1 = int(round(float(oc.get("x1", 0)) - cx0))
        if bx1 <= 4 or bx0 >= cw - 4:
            continue
        bx0 = max(1, bx0)
        bx1 = min(cw - 2, bx1)
        by0 = max(1, int(round(float(oc.get("y0", 0)))) - 2)
        by1 = min(ch - 2, int(round(float(oc.get("y1", 0)))) + 2)
        if by1 <= by0 + 2:
            continue
        col = (5, 150, 105)  # Emerald green for 8va / 8vb
        for xx in range(bx0, bx1, 10):
            x_end = min(bx1, xx + 6)
            draw.line([(xx, by0), (x_end, by0)], fill=col, width=2)
            draw.line([(xx, by1), (x_end, by1)], fill=col, width=2)
        draw.line([(bx0, by0), (bx0, by1)], fill=col, width=2)
        draw.line([(bx1, by0), (bx1, by1)], fill=col, width=2)
        oid = str(oc.get("id") or "O")
        olbl = f"{oid}:{oc.get('label') or '8va'}"
        tw = max(34, len(olbl) * 7 + 4)
        ly0 = max(1, by1 + 1) if by1 + 15 < ch else max(1, by0 - 14)
        draw.rectangle([bx0, ly0, min(cw - 2, bx0 + tw), min(ch - 2, ly0 + 13)], fill=col)
        draw.text((bx0 + 2, ly0 + 1), olbl, fill=(255, 255, 255), font=f_tick)
    return im


def render_workbuddy_spanner_plates_packed(
    active_jobs: list[Step4UnitJob],
    out_dir: Path,
    *,
    mode: str = "auto",
    target_max_width: int = 1080,
    target_max_height: int = 980,
    hairpins_by_uk: dict[str, list[dict[str, Any]]] | None = None,
    dynamics_by_uk: dict[str, list[dict[str, Any]]] | None = None,
    curves_by_uk: dict[str, list[dict[str, Any]]] | None = None,
    words_by_uk: dict[str, list[dict[str, Any]]] | None = None,
    octaves_by_uk: dict[str, list[dict[str, Any]]] | None = None,
    note_ticks_by_uk: dict[str, list[tuple[float, int]]] | None = None,
    rh_ticks_by_uk: dict[str, list[tuple[float, int]]] | None = None,
    lh_ticks_by_uk: dict[str, list[tuple[float, int]]] | None = None,
) -> list[dict[str, Any]]:
    """Render <=920x920px 100%-coverage spanner & expression sweep plates for ALL active units.
    - Grand-staff units (n_staves >= 2): 1 overlapping half-system plate per unit.
    - Single-staff units (n_staves == 1): vertically packed max 3 staves per sheet so hairpins (< / >)
      keep crisp vertical openings (~0.66x-0.95x instead of getting crushed to 0.45x).
      When hairpins_by_uk is provided, draws Teal (W#:<) / Magenta (W#:>) candidate boxes on each strip."""
    out_dir.mkdir(parents=True, exist_ok=True)
    f_title = _load_font(15)
    f_sub = _load_font(13)
    header_h = 30
    row_hdr = 20
    gap = 6
    max_tile_w = max(240, int(target_max_width) - 20)

    by_page: dict[int, list[Step4UnitJob]] = {}
    for j in active_jobs:
        by_page.setdefault(int(j.page_no), []).append(j)

    plates_out: list[dict[str, Any]] = []
    sheet_seq = 0

    def _save_packed_sheet(
        rows_in: list[tuple[str, Image.Image]],
        title_txt: str,
        fname: str,
    ) -> tuple[Path, int, int]:
        n_r = len(rows_in)
        avail_h = max(140, int(target_max_height) - header_h - n_r * (row_hdr + gap) - 8)
        per_row_max_h = max(84, avail_h // max(1, n_r))
        tiles_r: list[tuple[str, Image.Image]] = []
        for lbl_r, crop_im in rows_in:
            cw, ch = crop_im.size
            sc = min(1.0, float(max_tile_w) / max(1.0, float(cw)), float(per_row_max_h) / max(1.0, float(ch)))
            nw = max(1, int(round(cw * sc)))
            nh = max(1, int(round(ch * sc)))
            t_im = crop_im.resize((nw, nh), Image.Resampling.LANCZOS) if sc < 0.999 else crop_im
            tiles_r.append((f"{lbl_r} ({sc:.2f}x)", t_im))
        canvas_w = min(int(target_max_width), max(t[1].width for t in tiles_r) + 20)
        canvas_h = header_h + sum(row_hdr + t[1].height + gap for t in tiles_r) + 6
        canvas = Image.new("RGB", (canvas_w, canvas_h), (245, 247, 250))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([0, 0, canvas_w, header_h], fill=(20, 30, 48))
        draw.text((10, 6), title_txt, fill=(255, 255, 255), font=f_title)
        cur_y = header_h + 4
        for lbl_txt, t_im in tiles_r:
            draw.rectangle([8, cur_y, canvas_w - 8, cur_y + row_hdr], fill=(239, 246, 255))
            draw.text((14, cur_y + 2), lbl_txt, fill=(30, 64, 175), font=f_sub)
            cur_y += row_hdr
            px = max(9, (canvas_w - t_im.width) // 2)
            draw.rectangle([8, cur_y, canvas_w - 8, cur_y + t_im.height + 2], fill=(255, 255, 255), outline=(180, 195, 205))
            canvas.paste(t_im, (px, cur_y + 1))
            cur_y += t_im.height + gap
        out_p = out_dir / fname
        canvas.save(out_p, format="JPEG", quality=92, subsampling=0, optimize=True)
        return out_p, canvas.width, canvas.height

    def _crop_unit_span(j_obj: Step4UnitJob, s_i: int, e_i: int) -> Image.Image | None:
        src_p = Path(j_obj.ghost_path) if getattr(j_obj, "ghost_path", None) and Path(j_obj.ghost_path).is_file() else Path(j_obj.clean_path)
        if not src_p.is_file() or not j_obj.measure_boxes:
            return None
        im = Image.open(src_p).convert("RGB")
        w_im, h_im = im.size
        x0_p = float(j_obj.clean_bbox_px[0])
        avg_sp = max(6.0, sum(st.sp for st in j_obj.staves) / max(1, len(j_obj.staves)))
        pad_l = int(round(3.5 * avg_sp)) if s_i == 0 else int(round(1.0 * avg_sp))
        pad_r = int(round(1.2 * avg_sp))
        cx0 = max(0, int(round(j_obj.measure_boxes[s_i][0] - x0_p)) - pad_l)
        cx1 = min(w_im, int(round(j_obj.measure_boxes[e_i][1] - x0_p)) + pad_r)
        if cx1 <= cx0 + 20:
            return None
        cropped = im.crop((cx0, 0, cx1, h_im))
        cropped, _st_y0, _st_y1 = _apply_corridor_focus_tint(cropped, j_obj)
        hps = (hairpins_by_uk or {}).get(j_obj.unit_key)
        dyns = (dynamics_by_uk or {}).get(j_obj.unit_key)
        crvs = (curves_by_uk or {}).get(j_obj.unit_key)
        wrds = (words_by_uk or {}).get(j_obj.unit_key)
        octs = (octaves_by_uk or {}).get(j_obj.unit_key)
        nticks = (note_ticks_by_uk or {}).get(j_obj.unit_key)
        _y_off = 0.0
        if j_obj.staves and _st_y0 > 2:
            _clean_st_y0 = float(j_obj.staves[0].y0) - float(j_obj.clean_bbox_px[1])
            _y_off = float(_st_y0) - _clean_st_y0
        if hps or dyns or crvs or wrds or octs or nticks:
            cropped = _draw_hairpin_overlays_on_crop(
                cropped,
                hps,
                cx0=cx0,
                dynamics=dyns,
                curves=crvs,
                words=wrds,
                octaves=octs,
                note_ticks=nticks,
                staff_y0=_st_y0,
                staff_y1=_st_y1,
                y_offset=_y_off,
                sp=avg_sp,
            )
        return cropped

    for pno, p_jobs in sorted(by_page.items()):
        grand_jobs = [j for j in p_jobs if int(j.n_staves or 1) >= 2]
        single_jobs = [j for j in p_jobs if int(j.n_staves or 1) < 2]

        # 1. Grand-staff units (Piano/Organ/Harp/TAB): 1 overlapping half-system plate per unit with colored overlays + R2 outer ruler
        for j in grand_jobs:
            rec = render_workbuddy_spanner_plate(
                j,
                out_dir,
                target_max_width=target_max_width,
                target_max_height=target_max_height,
                hairpins=(hairpins_by_uk or {}).get(j.unit_key),
                dynamics=(dynamics_by_uk or {}).get(j.unit_key),
                curves=(curves_by_uk or {}).get(j.unit_key),
                words=(words_by_uk or {}).get(j.unit_key),
                octaves=(octaves_by_uk or {}).get(j.unit_key),
                note_ticks=(note_ticks_by_uk or {}).get(j.unit_key),
                rh_ticks=(rh_ticks_by_uk or {}).get(j.unit_key),
                lh_ticks=(lh_ticks_by_uk or {}).get(j.unit_key),
            )
            if rec:
                plates_out.append({
                    "page_no": pno,
                    "packing_mode": "grand_half_system",
                    "unit_keys": [j.unit_key],
                    "measures": rec["measures"],
                    "row_spans": rec["row_spans"],
                    "spanner_image_path": rec["spanner_image_path"],
                    "width_px": rec["width_px"],
                    "height_px": rec["height_px"],
                })

        if not single_jobs:
            continue

        # 2. Single-staff units: max 3 staves per sheet so hairpin openings never crush to 0.45x
        eff_mode = mode if mode in ("full", "half") else ("full" if len(single_jobs) > 12 else "half")
        if eff_mode == "full":
            chunk_sz = 3
            for start_k in range(0, len(single_jobs), chunk_sz):
                batch = single_jobs[start_k : start_k + chunk_sz]
                rows_in: list[tuple[str, Image.Image]] = []
                uks: list[str] = []
                all_ms: set[int] = set()
                for j in batch:
                    crop_im = _crop_unit_span(j, 0, len(j.measure_boxes) - 1)
                    if crop_im is None:
                        continue
                    inst_a = j.canonical_instrument or j.unit_key
                    rows_in.append((f"{j.unit_key} {inst_a} M{j.global_m_start}-M{j.global_m_end}", crop_im))
                    uks.append(j.unit_key)
                    all_ms.update(range(j.global_m_start, j.global_m_end + 1))
                if not rows_in:
                    continue
                sheet_seq += 1
                fname = f"p{pno:03d}_spanner_pack_{sheet_seq:02d}_full.jpg"
                out_p, pw, ph = _save_packed_sheet(
                    rows_in,
                    f"Corridor Spanner P{pno} #{sheet_seq} (D:dyn | W:</> | S/T:slur/tie | X:text)",
                    fname,
                )
                plates_out.append({
                    "page_no": pno,
                    "packing_mode": "single_full_packed",
                    "unit_keys": uks,
                    "measures": sorted(all_ms),
                    "row_spans": [sorted(all_ms)],
                    "spanner_image_path": str(out_p),
                    "width_px": pw,
                    "height_px": ph,
                })
        else:
            # Group by system_idx so stacked staves share aligned barlines cleanly, max 3 staves/sheet
            by_sys: dict[int, list[Step4UnitJob]] = {}
            for j in single_jobs:
                by_sys.setdefault(int(j.system_idx), []).append(j)
            for sidx, s_jobs in sorted(by_sys.items()):
                for start_k in range(0, len(s_jobs), 3):
                    batch = s_jobs[start_k : start_k + 3]
                    n_m_ref = min(len(j.measure_boxes) for j in batch if j.measure_boxes) if batch else 0
                    if n_m_ref <= 0:
                        continue
                    if n_m_ref >= 3:
                        mid = n_m_ref // 2
                        half_spans = [(0, mid, "L"), (mid, n_m_ref - 1, "R")]
                    else:
                        half_spans = [(0, n_m_ref - 1, "F")]
                    for s_i, e_i, tag in half_spans:
                        rows_in = []
                        uks = []
                        all_ms = set()
                        for j in batch:
                            e_clamped = min(len(j.measure_boxes) - 1, e_i)
                            s_clamped = min(e_clamped, s_i)
                            crop_im = _crop_unit_span(j, s_clamped, e_clamped)
                            if crop_im is None:
                                continue
                            gm_a = j.global_m_start + s_clamped
                            gm_b = j.global_m_start + e_clamped
                            inst_a = j.canonical_instrument or j.unit_key
                            rows_in.append((f"{j.unit_key} {inst_a} M{gm_a}-M{gm_b}", crop_im))
                            uks.append(j.unit_key)
                            all_ms.update(range(gm_a, gm_b + 1))
                        if not rows_in:
                            continue
                        sheet_seq += 1
                        fname = f"p{pno:03d}_s{sidx:02d}_spanner_pack_{sheet_seq:02d}_{tag}.jpg"
                        out_p, pw, ph = _save_packed_sheet(
                            rows_in,
                            f"Spanner Pack P{pno} S{sidx} #{sheet_seq} ({len(rows_in)} staves | Teal W:< cresc, Magenta W:> dim)",
                            fname,
                        )
                        plates_out.append({
                            "page_no": pno,
                            "packing_mode": "single_half_packed",
                            "unit_keys": uks,
                            "measures": sorted(all_ms),
                            "row_spans": [sorted(all_ms)],
                            "spanner_image_path": str(out_p),
                            "width_px": pw,
                            "height_px": ph,
                        })

    return plates_out


def render_workbuddy_micro_zoom_sheets(
    targets: list[dict[str, Any]],
    out_dir: Path,
    *,
    sheet_width: int = 1080,
    max_sheet_height: int = 1040,
    cols: int = 2,
    max_grid_rows_per_sheet: int = 2,
) -> list[dict[str, Any]]:
    """Pack high-DPI 2.5x-3x micro-crops of suspicious tiny marks (accidentals/♮, mp/mf dynamics,
    staccato/accent/tenuto articulations, and wide hairpin strips) into <=960x960 contact sheets.
    Zero ink occlusion: crops come straight from native clean_image_path with contrast sharpening
    and a tiny bottom-margin x-pointer tick."""
    if not targets:
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    for old_mz in out_dir.glob("micro_zoom_*.jpg"):
        try:
            old_mz.unlink()
        except Exception:
            pass

    from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

    def _load_font(sz: int) -> Any:
        for fp in (
            r"C:\Windows\Fonts\msyhbd.ttc",
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\arialbd.ttf",
            r"C:\Windows\Fonts\arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ):
            if os.path.isfile(fp):
                try:
                    return ImageFont.truetype(fp, sz)
                except Exception:
                    continue
        return ImageFont.load_default()

    f_hdr = _load_font(15)
    f_banner = _load_font(16)
    img_cache: dict[str, Image.Image] = {}

    def _get_src(path_s: str) -> Image.Image | None:
        if path_s in img_cache:
            return img_cache[path_s]
        if not path_s or not os.path.isfile(path_s):
            return None
        try:
            im = Image.open(path_s).convert("RGB")
            img_cache[path_s] = im
            return im
        except Exception:
            return None

    _hdr_colors = {
        "dup_chord": (127, 29, 29),     # deep crimson: check ♮/#
        "dynamic": (146, 64, 14),       # deep amber: check mp/mf/p/f
        "articulation": (30, 64, 175),  # deep blue: check . / > / -
        "hairpin": (15, 118, 110),      # deep teal: check < vs >
    }

    pad = 10
    banner_h = 30
    cell_w = (sheet_width - pad * (cols + 1)) // cols
    cell_hdr_h = 26
    cell_ptr_h = 12
    cell_img_h = 360
    cell_h = cell_hdr_h + cell_img_h + cell_ptr_h

    wide_w = sheet_width - 2 * pad
    wide_hdr_h = 24
    wide_img_h = 136
    wide_h = wide_hdr_h + wide_img_h

    def _render_tile(t: dict[str, Any], tw: int, th_img: int, hdr_h: int, with_ptr: bool) -> Image.Image | None:
        src = _get_src(str(t.get("image_path") or ""))
        if src is None:
            return None
        sw, sh = src.size
        box = t.get("crop_box") or (0, 0, sw, sh)
        x0 = max(0, min(sw - 4, int(round(float(box[0])))))
        y0 = max(0, min(sh - 4, int(round(float(box[1])))))
        x1 = max(x0 + 4, min(sw, int(round(float(box[2])))))
        y1 = max(y0 + 4, min(sh, int(round(float(box[3])))))
        crop = src.crop((x0, y0, x1, y1))
        cw, ch = crop.size
        # Fit into (tw - 6, th_img - 4) preserving aspect ratio, up to 3.2x zoom for crisp tiny marks
        scale = min((tw - 6) / max(1, cw), (th_img - 4) / max(1, ch), 3.2)
        nw = max(8, int(round(cw * scale)))
        nh = max(8, int(round(ch * scale)))
        crop_z = crop.resize((nw, nh), Image.Resampling.LANCZOS)
        crop_z = ImageEnhance.Contrast(crop_z).enhance(1.22)
        crop_z = crop_z.filter(ImageFilter.SHARPEN)

        tot_h = hdr_h + th_img + (cell_ptr_h if with_ptr else 0)
        tile = Image.new("RGB", (tw, tot_h), (255, 255, 255))
        dr = ImageDraw.Draw(tile)
        kind = str(t.get("kind") or "articulation")
        bg_c = _hdr_colors.get(kind, (30, 41, 59))
        dr.rectangle([0, 0, tw - 1, hdr_h - 1], fill=bg_c)
        lbl = str(t.get("label") or t.get("id") or "")
        dr.text((7, 4), lbl[:34], fill=(255, 255, 255), font=f_hdr)

        ox = (tw - nw) // 2
        oy = hdr_h + (th_img - nh) // 2
        tile.paste(crop_z, (ox, oy))
        dr.rectangle([0, 0, tw - 1, tot_h - 1], outline=(148, 163, 184), width=1)

        if with_ptr and t.get("focus_x") is not None:
            fx = float(t["focus_x"])
            px = int(round(ox + (fx - x0) * scale))
            px = max(6, min(tw - 7, px))
            py_top = hdr_h + th_img + 1
            py_bot = tot_h - 2
            dr.polygon([(px, py_top), (px - 5, py_bot), (px + 5, py_bot)], fill=(220, 38, 38))
        return tile

    grid_items = [t for t in targets if str(t.get("kind") or "") != "hairpin"]
    wide_items = [t for t in targets if str(t.get("kind") or "") == "hairpin"]

    # Pack into sheets keeping every sheet strictly <= sheet_width x max_sheet_height
    sheets_spec: list[tuple[list[dict[str, Any]], list[dict[str, Any]]]] = []
    g_per_sheet = max(1, cols * max_grid_rows_per_sheet)
    gi = 0
    wi = 0
    while gi < len(grid_items) or wi < len(wide_items):
        cur_g: list[dict[str, Any]] = []
        cur_w: list[dict[str, Any]] = []
        used_h = banner_h + pad
        # Add up to max_grid_rows_per_sheet grid rows
        for _ in range(max_grid_rows_per_sheet):
            if gi >= len(grid_items):
                break
            if used_h + cell_h + pad > max_sheet_height and (cur_g or cur_w):
                break
            row_slice = grid_items[gi : gi + cols]
            cur_g.extend(row_slice)
            gi += len(row_slice)
            used_h += cell_h + pad
        # Fill remaining vertical room on the same sheet with wide hairpin strips
        while wi < len(wide_items) and (used_h + wide_h + pad <= max_sheet_height or (not cur_g and not cur_w)):
            cur_w.append(wide_items[wi])
            wi += 1
            used_h += wide_h + pad
        if not cur_g and not cur_w:
            break
        sheets_spec.append((cur_g, cur_w))

    sheets_out: list[dict[str, Any]] = []
    for s_idx, (sg, sw_list) in enumerate(sheets_spec, start=1):
        g_rows = (len(sg) + cols - 1) // cols if sg else 0
        tot_h = banner_h + pad + g_rows * (cell_h + pad) + len(sw_list) * (wide_h + pad)
        canvas = Image.new("RGB", (sheet_width, max(80, tot_h)), (248, 250, 252))
        dr_c = ImageDraw.Draw(canvas)
        dr_c.rectangle([0, 0, sheet_width - 1, banner_h - 1], fill=(15, 23, 42))
        dr_c.text(
            (12, 6),
            f"Micro-Zoom Sheet #{s_idx} (Focus ONLY on each tile's target mark; ignore surrounding notes)",
            fill=(255, 255, 255),
            font=f_banner,
        )
        y_cur = banner_h + pad
        included_ids: list[str] = []
        for idx_g, tg in enumerate(sg):
            r_i = idx_g // cols
            c_i = idx_g % cols
            tile_im = _render_tile(tg, cell_w, cell_img_h, cell_hdr_h, with_ptr=True)
            if tile_im is not None:
                canvas.paste(tile_im, (pad + c_i * (cell_w + pad), y_cur + r_i * (cell_h + pad)))
                included_ids.append(str(tg.get("id") or ""))
        if g_rows:
            y_cur += g_rows * (cell_h + pad)
        for tw_it in sw_list:
            tile_w = _render_tile(tw_it, wide_w, wide_img_h, wide_hdr_h, with_ptr=False)
            if tile_w is not None:
                canvas.paste(tile_w, (pad, y_cur))
                y_cur += wide_h + pad
                included_ids.append(str(tw_it.get("id") or ""))

        out_p = out_dir / f"micro_zoom_{s_idx:02d}.jpg"
        canvas.save(out_p, format="JPEG", quality=93, subsampling=0)
        sheets_out.append({
            "sheet_no": s_idx,
            "image_path": str(out_p),
            "width_px": canvas.size[0],
            "height_px": canvas.size[1],
            "tile_count": len(included_ids),
            "item_ids": included_ids,
        })

    for im in img_cache.values():
        try:
            im.close()
        except Exception:
            pass
    return sheets_out


def render_single_bar_windows_for_unit(
    job: Step4UnitJob,
    staves_matched: list[dict[str, Any]],
    anchors_by_m: dict[int, list[dict[str, Any]]],
    bar_indices: list[int],
    zoom_clean_dir: Path,
    anchored_dir: Path,
) -> list[dict[str, Any]]:
    """Render dedicated 3x-4x single-measure zoomed dual-image windows for verified bar indices (used by 'max' Pass 2)."""
    valid_idxs = [i for i in bar_indices if 0 <= i < len(job.measure_boxes)]
    if not valid_idxs:
        return []
    return _render_zoomed_reading_windows(
        job,
        staves_matched,
        anchors_by_m,
        zoom_clean_dir,
        anchored_dir,
        win_ranges_override=[(i, i) for i in valid_idxs],
    )


_ACC_DRAFT_TO_ALTER: dict[str, float] = {
    "sharp": 1.0,
    "flat": -1.0,
    "natural": 0.0,
    "double-sharp": 2.0,
    "flat-flat": -2.0,
}

_KEY_NAME_TO_CHROMATIC: dict[str, int] = {
    "C": 0, "BB": -2, "B-": -2, "EB": -9, "E-": -9, "F": -7,
    "A": -3, "G": -5, "D": 2, "AB": -4, "DB": 1, "E": 4, "B": -1,
}


def _chromatic_to_fifths_delta(chromatic: int) -> int:
    """Return (concert_fifths - written_fifths) mod 12 wrapped to [-6, +6]."""
    delta_f = (int(chromatic) * 7) % 12
    if delta_f > 6:
        delta_f -= 12
    return delta_f


def _wrap_fifths(raw: int) -> int:
    v = int(raw)
    while v > 7:
        v -= 12
    while v < -7:
        v += 12
    return v


def _unit_transposition_info(job: Step4UnitJob) -> tuple[bool, int]:
    """Return (writes_key_sig, chromatic_shift) for a unit on its page."""
    probe = f"{job.canonical_instrument or ''} {job.label_zh or ''}".lower()
    is_pitched_string = (
        str(job.staff_type or "5-line").lower() == "5-line"
        and any(k in probe for k in ("violin", "viola", "cello", "contrabass", "double bass", "contrebasse", "提琴"))
    )
    if (job.is_unpitched and not is_pitched_string) or str(job.staff_type or "").lower() in ("1-line", "drum-kit", "tab"):
        return False, 0
    is_keyless_perc = (not is_pitched_string) and any(
        k in probe for k in ("timpani", "timp", "pauken", "定音鼓", "percussion", "drum", "打击")
    )
    segs = list(getattr(job, "transposition_segments", None) or [])
    seg_cur = None
    for s in segs:
        if not isinstance(s, dict):
            continue
        fp = int(s.get("from_page") or 1)
        if fp <= int(job.page_no or 1):
            seg_cur = s
    if seg_cur is None and segs and isinstance(segs[0], dict):
        seg_cur = segs[0]
    if isinstance(seg_cur, dict):
        if seg_cur.get("unpitched") and not is_pitched_string:
            return False, 0
        wks = True if is_pitched_string else bool(seg_cur.get("writes_key_sig", not is_keyless_perc))
        chrom = 0 if is_pitched_string else int(seg_cur.get("chromatic") or 0)
        return wks, chrom
    tk = str((job.staves[0].transposition_key if job.staves else "C") or "C").strip().upper()
    return (not is_keyless_perc), _KEY_NAME_TO_CHROMATIC.get(tk, 0)


def recompute_unit_anchor_pitches(
    unit_rec: dict[str, Any],
    eff_fifths_by_staff: dict[int, int],
    eff_clef_by_staff: dict[int, str],
) -> int:
    """Recompute pitch_draft on every note anchor of a unit after key_fifths or clef reconciliation.
    Returns the number of note anchors whose pitch_draft changed."""
    sm_by_st = {
        int(sm.get("staff_local_idx") or 1): sm
        for sm in (unit_rec.get("staves_matched") or [])
        if isinstance(sm, dict)
    }
    _ALTER_TO_SYM = {0.0: "", 1.0: "#", -1.0: "b", 2.0: "##", -2.0: "bb"}
    changed = 0
    for m in (unit_rec.get("measures") or []):
        gm = int(m.get("global_m") or 0)
        active_bar_alter: dict[tuple[int, str, int], float] = {}
        m_ancs = [a for a in (m.get("anchors") or []) if isinstance(a, dict) and a.get("kind") == "note" and a.get("staff_pos") is not None]
        m_ancs.sort(key=lambda a: (int(a.get("staff") or 1), float(a.get("cx_clean") or 0.0), float(a.get("cy_clean") or 0.0)))
        for a in m_ancs:
            st_i = int(a.get("staff") or 1)
            sm = sm_by_st.get(st_i) or {}
            cur_clef = (
                eff_clef_by_staff.get(st_i)
                or sm.get("effective_clef")
                or sm.get("detected_clef")
                or sm.get("prior_clef")
                or "G2"
            )
            if str(cur_clef).upper() in ("TAB", "PERC"):
                continue
            cx_a = float(a.get("cx_clean") or 0.0)
            for ce in (sm.get("clef_events") or []):
                if not isinstance(ce, dict) or not ce.get("clef"):
                    continue
                gm_ce = int(ce.get("global_m") or 0)
                cx_ce = float(ce.get("cx_clean") or 0.0)
                if gm_ce < gm or (gm_ce == gm and cx_ce <= cx_a + 1.0):
                    cur_clef = str(ce["clef"])
            eff_f = eff_fifths_by_staff.get(st_i)
            if eff_f is None:
                eff_f = sm.get("effective_key_fifths")
            if eff_f is None:
                eff_f = int(sm.get("prior_fifths") or 0)
            acc_d = str(a.get("accidental_draft") or "").strip().lower()
            exp_alt = _ACC_DRAFT_TO_ALTER.get(acc_d)
            # Recover printed natural signs that were dropped when Step 2 prior_fifths had the wrong sign
            # (e.g. Step 2 gave +3 sharps so Copista's A-natural/B-natural had key_sig_alter==0; after
            # consensus switches effective_key_fifths to -3 flats, restore accidental_draft='natural'!)
            if exp_alt is None and a.get("copista_alter_raw") == 0.0 and a.get("bar_has_natural"):
                p_nat = pitch_from_staff_pos(str(cur_clef), int(a["staff_pos"]), int(eff_f), explicit_alter=0.0)
                if key_sig_alter(p_nat[0], int(eff_f)) != 0:
                    acc_d = "natural"
                    a["accidental_draft"] = "natural"
                    exp_alt = 0.0
            elif acc_d == "natural":
                p_nat = pitch_from_staff_pos(str(cur_clef), int(a["staff_pos"]), int(eff_f), explicit_alter=0.0)
                if key_sig_alter(p_nat[0], int(eff_f)) == 0:
                    a["accidental_draft"] = None
            # Standard Western in-measure accidental carry-over (same staff + step + octave)
            p_diat = pitch_from_staff_pos(str(cur_clef), int(a["staff_pos"]), int(eff_f), explicit_alter=0.0)
            m_dp = re.fullmatch(r"([A-G])(-?\d+)", p_diat)
            bar_key = (st_i, m_dp.group(1), int(m_dp.group(2))) if m_dp else None
            if bar_key is not None:
                if exp_alt is not None:
                    active_bar_alter[bar_key] = float(exp_alt)
                elif bar_key in active_bar_alter:
                    carry_alt_f = active_bar_alter[bar_key]
                    carry_sym = _ALTER_TO_SYM.get(carry_alt_f, "")
                    near_syms = list(a.get("nearby_printed_acc_syms") or [])
                    if any(s != carry_sym for s in near_syms):
                        active_bar_alter.pop(bar_key, None)
                    else:
                        exp_alt = carry_alt_f
            new_p = pitch_from_staff_pos(str(cur_clef), int(a["staff_pos"]), int(eff_f), explicit_alter=exp_alt)
            if new_p != a.get("pitch_draft"):
                a["pitch_draft"] = new_p
                changed += 1
    return changed


def _reconcile_page_key_and_clef_consensus(
    units_out: list[dict[str, Any]],
    jobs_by_uk: dict[str, Step4UnitJob],
    zoom_clean_dir: Path,
    anchored_dir: Path,
    *,
    score_mode: str = "transposing",
    uses_key_signatures: bool = True,
) -> bool:
    """Universal Step 4a cross-staff key-signature & track-clef consensus.
    Uses Copista's high-resolution bar-head `detected_key_fifths` (mapped to concert pitch via
    track transposition) and `detected_clef` to fix systematic Step 2 low-res key/clef misreads
    (e.g. 3 flats misread as 2 flats across an entire orchestral page), with strict anti-false-positive
    guards for concert-pitch scores, keyless/atonal scores, dual-confirmed staves, enharmonic spellings
    (e.g. Db -5 vs C# +7), and mislabeled transposing instruments."""
    from collections import Counter

    any_changed = False
    is_concert_score = str(score_mode or "transposing").strip().lower() in ("concert", "concert_c", "c_score")
    # Group units by (page_no, system_idx) and by page_no
    by_sys: dict[tuple[int, int], list[dict[str, Any]]] = {}
    by_page: dict[int, list[dict[str, Any]]] = {}
    for u in units_out:
        pno = int(u.get("page_no") or 0)
        sidx = int(u.get("system_idx") or 0)
        by_sys.setdefault((pno, sidx), []).append(u)
        by_page.setdefault(pno, []).append(u)

    # 1. Track-level opening clef consensus per page (fills missed detected_clef on sibling systems of same track)
    track_clef_votes: dict[tuple[int, str, int], Counter[str]] = {}
    for u in units_out:
        job = jobs_by_uk.get(str(u.get("unit_key") or ""))
        if not job or job.is_unpitched or str(job.staff_type or "").lower() in ("1-line", "drum-kit", "tab"):
            continue
        pno = int(u.get("page_no") or 0)
        tid = str((job.track_ids[0] if job.track_ids else "") or u.get("unit_key") or "")
        for sm in (u.get("staves_matched") or []):
            if not isinstance(sm, dict):
                continue
            dc = sm.get("detected_clef")
            if dc and str(dc).upper() not in ("TAB", "PERC"):
                st_i = int(sm.get("staff_local_idx") or 1)
                track_clef_votes.setdefault((pno, tid, st_i), Counter())[str(dc)] += 1

    # 2. Concert-pitch key signature votes per system and per page (normalized mod 12 for enharmonic agreement)
    def _is_confirmed_keyless_brass(job_b: Step4UnitJob, sm_b: dict[str, Any]) -> bool:
        _pb = f"{job_b.canonical_instrument or ''} {job_b.label_zh or ''}".lower()
        if not any(k in _pb for k in ("trumpet", "cornet", "horn", "tromba", "trompete", "小号", "圆号")):
            return False
        return int(sm_b.get("prior_fifths") or 0) == 0 and sm_b.get("detected_key_fifths") == 0

    sys_concert_votes: dict[tuple[int, int], list[int]] = {}
    page_concert_votes: dict[int, list[int]] = {}
    if uses_key_signatures:
        for u in units_out:
            job = jobs_by_uk.get(str(u.get("unit_key") or ""))
            if not job:
                continue
            wks, chrom = _unit_transposition_info(job)
            if not wks:
                continue
            delta_f = 0 if is_concert_score else _chromatic_to_fifths_delta(chrom)
            pno = int(u.get("page_no") or 0)
            sidx = int(u.get("system_idx") or 0)
            for sm in (u.get("staves_matched") or []):
                if not isinstance(sm, dict):
                    continue
                if _is_confirmed_keyless_brass(job, sm):
                    continue
                dk = sm.get("detected_key_fifths")
                if dk is None:
                    continue
                try:
                    dk_i = int(dk)
                except (TypeError, ValueError):
                    continue
                if -7 <= dk_i <= 7:
                    cf = _wrap_fifths(dk_i + delta_f)
                    sys_concert_votes.setdefault((pno, sidx), []).append(cf)
                    page_concert_votes.setdefault(pno, []).append(cf)

    def _pick_consensus(votes: list[int], min_votes: int = 2, min_ratio: float = 0.60) -> tuple[int | None, int, int]:
        if len(votes) < min_votes:
            return None, 0, len(votes)
        # Group by mod-12 enharmonic class so B(+5) and Cb(-7) agree, then pick the most common / simplest spelling
        mod_groups: dict[int, list[int]] = {}
        for v in votes:
            mod_groups.setdefault(v % 12, []).append(v)
        best_mod, grp = max(mod_groups.items(), key=lambda kv: len(kv[1]))
        best_c = len(grp)
        if best_c >= min_votes and (best_c / len(votes)) >= min_ratio:
            # Prefer the exact spelling most frequently voted; break ties by smaller |fifths| (e.g. -5 over +7)
            best_v = min(Counter(grp).items(), key=lambda kv: (-kv[1], abs(kv[0])))[0]
            return int(best_v), int(best_c), len(votes)
        return None, int(best_c), len(votes)

    sys_consensus: dict[tuple[int, int], tuple[int | None, str]] = {}
    for (pno, sidx) in by_sys:
        if not uses_key_signatures:
            sys_consensus[(pno, sidx)] = (None, "score_keyless")
            continue
        sv = sys_concert_votes.get((pno, sidx)) or []
        pv = page_concert_votes.get(pno) or []
        # Prefer per-system consensus when >=2 staves vote cleanly (preserves mid-page modulations!)
        cf_s, cnt_s, tot_s = _pick_consensus(sv, min_votes=2, min_ratio=0.60)
        if cf_s is not None:
            sys_consensus[(pno, sidx)] = (cf_s, f"system_consensus({cnt_s}/{tot_s})")
            continue
        # Fallback to page-wide consensus (helps solo/chamber/piano pages with 1-2 staves per system)
        cf_p, cnt_p, tot_p = _pick_consensus(pv, min_votes=2, min_ratio=0.65)
        if cf_p is not None:
            sys_consensus[(pno, sidx)] = (cf_p, f"page_consensus({cnt_p}/{tot_p})")
            continue
        sys_consensus[(pno, sidx)] = (None, "no_consensus")

    # 3. Apply effective_key_fifths & effective_clef to every unit; recompute anchors + re-render affected windows
    for u in units_out:
        uk = str(u.get("unit_key") or "")
        job = jobs_by_uk.get(uk)
        if not job:
            continue
        pno = int(u.get("page_no") or 0)
        sidx = int(u.get("system_idx") or 0)
        tid = str((job.track_ids[0] if job.track_ids else "") or uk)
        wks, chrom = _unit_transposition_info(job)
        delta_f = 0 if is_concert_score else _chromatic_to_fifths_delta(chrom)
        cf_cons, cons_src = sys_consensus.get((pno, sidx), (None, "no_consensus"))

        eff_fifths_by_st: dict[int, int] = {}
        eff_clef_by_st: dict[int, str] = {}
        needs_recompute = False

        for sm in (u.get("staves_matched") or []):
            if not isinstance(sm, dict):
                continue
            st_i = int(sm.get("staff_local_idx") or 1)
            pr_f = int(sm.get("prior_fifths") or 0)
            pr_c = str(sm.get("prior_clef") or "G2")
            det_c = sm.get("detected_clef")
            det_f = sm.get("detected_key_fifths")
            det_fi: int | None = None
            if det_f is not None:
                try:
                    _tmp_df = int(det_f)
                    if -7 <= _tmp_df <= 7:
                        det_fi = _tmp_df
                except (TypeError, ValueError):
                    det_fi = None

            # Effective clef: detected_clef -> track-page consensus -> prior_clef
            eff_c = str(det_c) if det_c else None
            if not eff_c:
                tv = track_clef_votes.get((pno, tid, st_i))
                if tv:
                    eff_c = tv.most_common(1)[0][0]
            if not eff_c:
                eff_c = pr_c
            eff_c = resolve_c_clef_conflict(pr_c, eff_c) or eff_c
            sm["effective_clef"] = eff_c
            eff_clef_by_st[st_i] = eff_c
            if eff_c != pr_c:
                needs_recompute = True

            # Effective key_fifths with strict anti-false-positive guards
            if not uses_key_signatures or not wks:
                eff_f = 0
                sm["key_fifths_source"] = "keyless_instrument" if uses_key_signatures else "score_keyless"
            elif det_fi is not None and det_fi == pr_f:
                # Invariant A: Dual confirmation (Step 2 AND Copista both independently read the exact same key sig
                # on this staff). NEVER override it with another staff's transposition math! Protects keyless brass,
                # concert-pitch scores, mislabeled A-vs-Bb clarinets, enharmonic spellings, and polytonal scores.
                eff_f = pr_f
                sm["key_fifths_source"] = "dual_confirmed"
            elif cf_cons is not None:
                cand_w = _wrap_fifths(cf_cons - delta_f)
                # Invariant D (Atonal / keyless score guard): When concert consensus is 0 (no key sigs on C staves)
                # AND neither Step 2 (pr_f==0) nor Copista (det_fi in None/0) saw any key sig on this transposing
                # staff (delta_f != 0), NEVER fabricate a transposed key signature (e.g. -3 on atonal Clarinet in A
                # or +2 on atonal Trumpet in Bb)! In genuine tonal C-major scores, Copista or Step 2 reads the
                # printed sharps/flats on the transposing staff.
                if cf_cons == 0 and delta_f != 0 and pr_f == 0 and det_fi in (None, 0):
                    eff_f = 0
                    sm["key_fifths_source"] = "atonal_keyless_guard"
                # Invariant C: Preserve publisher's enharmonic spelling (e.g. Db -5 instead of C# +7)
                elif det_fi is not None and (cand_w - det_fi) % 12 == 0:
                    eff_f = det_fi
                    sm["key_fifths_source"] = f"{cons_src}_enharmonic"
                elif delta_f != 0 and det_fi is not None and abs(cand_w - det_fi) >= 2 and abs(cand_w - pr_f) >= 2:
                    # Invariant B (transposing instruments ONLY, delta_f != 0): Consensus disagrees strongly with
                    # BOTH Copista and Step 2 on this transposing staff (likely wrong transposition tag, e.g.
                    # Clarinet in A tagged as Bb). Trust local Copista and flag visual_check instead of slamming
                    # a wrong transposed key onto it. C-instruments (delta_f == 0) always follow strong consensus!
                    eff_f = det_fi
                    sm["key_fifths_source"] = "transposition_conflict_visual_check"
                else:
                    eff_f = cand_w if -7 <= cand_w <= 7 else pr_f
                    sm["key_fifths_source"] = cons_src
            elif det_fi is not None and (pr_f == 0 or abs(det_fi - pr_f) <= 2):
                eff_f = det_fi
                sm["key_fifths_source"] = "single_staff_copista"
            else:
                eff_f = pr_f
                sm["key_fifths_source"] = "step2_prior"

            sm["effective_key_fifths"] = int(eff_f)
            eff_fifths_by_st[st_i] = int(eff_f)
            if int(eff_f) != pr_f:
                needs_recompute = True

        if needs_recompute and u.get("draft_mode") == "copista_5line":
            n_pitch_upd = recompute_unit_anchor_pitches(u, eff_fifths_by_st, eff_clef_by_st)
            if n_pitch_upd > 0 or any(
                int(sm.get("effective_key_fifths") or 0) != int(sm.get("prior_fifths") or 0)
                for sm in (u.get("staves_matched") or [])
                if isinstance(sm, dict)
            ):
                any_changed = True
                # Re-render anchored reading windows so red pitch labels reflect the true key/clef
                if str(u.get("recommended_tier") or "") != "skip" and (u.get("reading_windows") or []):
                    anchors_by_m_u = {
                        int(m.get("global_m") or 0): list(m.get("anchors") or [])
                        for m in (u.get("measures") or [])
                        if m.get("global_m") is not None
                    }
                    density_by_m_u = {
                        int(m.get("global_m") or 0): dict(m.get("density") or {})
                        for m in (u.get("measures") or [])
                        if m.get("global_m") is not None
                    }
                    n_mb_u = len(job.measure_boxes or [])
                    win_ranges_u = [
                        (
                            max(0, min(n_mb_u - 1, int(rw["global_m_start"]) - int(job.global_m_start))),
                            max(0, min(n_mb_u - 1, int(rw["global_m_end"]) - int(job.global_m_start))),
                        )
                        for rw in (u.get("reading_windows") or [])
                        if n_mb_u > 0
                        and rw.get("global_m_start") is not None
                        and rw.get("global_m_end") is not None
                    ]
                    if win_ranges_u:
                        rw_new = _render_zoomed_reading_windows(
                            job,
                            list(u.get("staves_matched") or []),
                            anchors_by_m_u,
                            zoom_clean_dir,
                            anchored_dir,
                            win_ranges_override=win_ranges_u,
                            hide_anchor_boxes=bool(u.get("hide_anchor_boxes", False)),
                        )
                        rec_tier_u = str(u.get("recommended_tier") or "dense")
                        for rw in rw_new:
                            rw["density_summary"] = _aggregate_window_density(
                                rw.get("measures_in_window") or [], density_by_m_u
                            )
                            rw["recommended_tier"] = rec_tier_u
                        u["reading_windows"] = rw_new
    return any_changed


def _get_available_ram_gb() -> float:
    """Return currently available physical RAM in GB (best-effort, zero extra dependencies)."""
    try:
        if os.name == "nt":
            import ctypes

            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            ms = _MEMORYSTATUSEX()
            ms.dwLength = ctypes.sizeof(ms)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                return float(ms.ullAvailPhys) / 1e9
        else:
            meminfo = Path("/proc/meminfo")
            if meminfo.is_file():
                for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if line.startswith("MemAvailable:"):
                        kb = float(line.split()[1])
                        return kb / 1e6
    except Exception:
        pass
    return 0.0


def _choose_step4a_workers(n_pending_neural: int) -> tuple[int, int]:
    """Choose safe (n_workers, torch_threads_per_worker) for CPU Copista 4a multiprocessing."""
    cpu_cnt = max(1, int(os.cpu_count() or 1))
    env_raw = str(os.environ.get("NOTELENS_STEP4A_WORKERS") or "").strip()
    if env_raw:
        try:
            forced = max(1, min(8, int(env_raw)))
            if forced == 1 or n_pending_neural < 2:
                return 1, 0
            nw = min(forced, n_pending_neural)
            return nw, max(1, cpu_cnt // nw)
        except ValueError:
            pass
    # Small runs (<6 units): process-spawn + model load overhead outweighs parallelism
    if n_pending_neural < 6 or cpu_cnt < 4:
        return 1, 0
    max_by_cpu = min(4, max(2, cpu_cnt // 3)) if cpu_cnt >= 6 else 2
    avail_gb = _get_available_ram_gb()
    max_by_ram = max(1, int((avail_gb - 2.5) // 1.3)) if avail_gb > 0.0 else 2
    n_workers = max(1, min(4, n_pending_neural // 2, max_by_cpu, max_by_ram))
    if n_workers <= 1:
        return 1, 0
    return n_workers, max(1, cpu_cnt // n_workers)


def _precision_win_ranges_for_unit(
    j_obj: Step4UnitJob,
    max_bars_per_window: int | None,
    tier_val: str = "dense",
    density_map: dict[int, dict[str, Any]] | None = None,
) -> list[tuple[int, int]] | None:
    if max_bars_per_window is None or int(max_bars_per_window) <= 0:
        return None
    # Only micro-slice genuinely dense/note-heavy units into 1-2 bar windows;
    # simple/resting units (e.g. resting top staff carrying only chord symbols) stay 1 window.
    if tier_val != "dense":
        return None
    n_m = len(j_obj.measure_boxes)
    if n_m <= 0:
        return None
    step = max(1, int(max_bars_per_window))
    # Ultra-dense multi-staff bars (e.g. Ravel 32nd-note piano with >=22 notes or >=10 accidentals in a bar):
    # slice to 1 bar per window so desktop Agents' ViewImage never blurs wide strips and never needs PIL cropping!
    if step > 1 and density_map and j_obj.n_staves >= 2 and not j_obj.is_tab_pair:
        max_bar_n = max((int(d.get("note_count") or 0) for d in density_map.values()), default=0)
        max_bar_acc = max((int(d.get("det_accid_count") or 0) for d in density_map.values()), default=0)
        if max_bar_n >= 22 or max_bar_acc >= 10:
            step = 1
    return [(i, min(n_m - 1, i + step - 1)) for i in range(0, n_m, step)]


def _should_hide_anchors_for_unit(j_obj: Step4UnitJob, hide_tab_anchor_boxes: bool) -> bool:
    if not hide_tab_anchor_boxes:
        return False
    return bool(j_obj.is_tab_pair or str(j_obj.staff_type or "").strip().lower() in ("drum-kit", "tab"))


def _compute_single_step4a_unit(
    job: Step4UnitJob,
    zoom_clean_dir: Path,
    anchored_dir: Path,
    tmp_dir: Path,
    *,
    max_bars_per_window: int | None,
    hide_tab_anchor_boxes: bool,
    expected_slope: float | None = None,
    model: Any = None,
    cop_pipe: Any = None,
    read_revised: Any = None,
) -> tuple[dict[str, Any], Any, Any, Any]:
    """Compute Step 4a anchors, density, and zoomed reading windows for one unit."""
    hide_anch_this = _should_hide_anchors_for_unit(job, hide_tab_anchor_boxes)
    cur_mb_sig = _measure_boxes_sig(job)
    raw_im = Image.open(job.clean_path).convert("L")
    bypass_drum = is_drum_kit_job(job)
    bypass_tab = is_tab_only_job(job)
    scale = 1.0
    omr_w = raw_im.width

    if bypass_drum or bypass_tab:
        draft_mode = "drum_kit_vlm_direct" if bypass_drum else "tab_vlm_direct"
        staves_matched = [
            {
                "staff_local_idx": st.staff_local_idx,
                "staff_id": st.staff_id,
                "copista_staff_idx": None,
                "y0_clean": round(st.y0 - job.clean_bbox_px[1], 2),
                "y1_clean": round(st.y1 - job.clean_bbox_px[1], 2),
                "sp": round(st.sp, 2),
                "prior_clef": st.clef,
                "prior_fifths": st.key_fifths,
                "staff_lines": int(getattr(st, "staff_lines", 5) or (job.tab_lines if bypass_tab and job.tab_lines else 5)),
                "detected_clef": None,
                "clef_events": [],
            }
            for st in job.staves
        ]
        anchors: list[dict[str, Any]] = []
        det_counts_by_m: dict[int, dict[str, int]] = {}
    else:
        if model is None:
            from app.copista_adapter import _get_evidence_model
            from copisteria import pipeline as _cop_pipe
            from copisteria.revise import read_revised as _read_revised

            model = _get_evidence_model()
            cop_pipe = _cop_pipe
            read_revised = _read_revised

        avg_sp = sum(st.sp for st in job.staves) / max(1, len(job.staves))
        if avg_sp > 0 and avg_sp < 13.5:
            scale = min(1.85, 15.0 / avg_sp)
        if raw_im.width * scale < 1500:
            scale = max(scale, min(2.0, 1600.0 / max(1, raw_im.width)))

        omr_w = max(1, int(round(raw_im.width * scale)))
        omr_h = max(1, int(round(raw_im.height * scale)))
        omr_im = raw_im.resize((omr_w, omr_h), Image.Resampling.LANCZOS) if abs(scale - 1.0) > 1e-3 else raw_im

        pad_x = 60
        pad_y = max(110, int(round(omr_h * 0.25)))
        canvas = Image.new("L", (omr_w + 2 * pad_x, omr_h + 2 * pad_y), 255)
        canvas.paste(omr_im, (pad_x, pad_y))
        tmp_png = tmp_dir / f"{job.unit_key}.png"
        for _sc_old in tmp_dir.glob(f"{tmp_png.stem}.*"):
            try:
                _sc_old.unlink(missing_ok=True)
            except OSError:
                pass
        canvas.save(tmp_png)

        try:
            dets, cands, feats = cop_pipe.inputs(tmp_png, model)
            det_counts_by_m = _collect_det_symbol_counts(job, dets, scale, pad_x, pad_y)
            if str(job.staff_type or "").lower() == "1-line":
                draft_mode = "percussion_dets"
                staves_matched, anchors = _extract_1line_percussion_anchors(job, dets, scale, pad_x, pad_y)
            else:
                draft_mode = "copista_5line"
                rd_res = read_revised(
                    dets,
                    canvas.width,
                    canvas.height,
                    model,
                    device="cpu",
                    attention=False,
                    image=canvas,
                    cands=cands,
                    feats=feats,
                )
                staves_matched, anchors = _extract_5line_anchors(
                    job, rd_res, scale, pad_x, pad_y, dets=dets, expected_slope=expected_slope
                )
                if is_tab_pair_job(job):
                    draft_mode = "copista_5line_plus_tab"
                    tab_local_idxs = {
                        st.staff_local_idx
                        for st in job.staves
                        if str(st.clef or "").strip().upper() == "TAB" or int(getattr(st, "staff_lines", 5) or 5) != 5
                    }
                    if tab_local_idxs:
                        anchors = [a for a in anchors if int(a.get("staff") or 1) not in tab_local_idxs]
        finally:
            for tmp_f in tmp_dir.glob(f"{job.unit_key}.*"):
                try:
                    tmp_f.unlink()
                except OSError:
                    pass

    anchors_by_m: dict[int, list[dict[str, Any]]] = {}
    for a in anchors:
        anchors_by_m.setdefault(int(a["global_m"]), []).append(a)

    density_by_m = _compute_measure_density_metrics(
        job, staves_matched, anchors_by_m, det_counts_by_m, raw_im
    )
    if draft_mode == "copista_5line" and model is not None:
        _rescued = _rescue_dense_measures_with_copista(
            job,
            raw_im,
            staves_matched,
            anchors_by_m,
            density_by_m,
            int(omr_w),
            model,
            cop_pipe,
            read_revised,
            tmp_dir,
        )
        if _rescued:
            density_by_m = _compute_measure_density_metrics(
                job, staves_matched, anchors_by_m, det_counts_by_m, raw_im
            )
        _hb_rescued = _incremental_halfbar_rescan_dense_measures(
            job,
            raw_im,
            staves_matched,
            anchors_by_m,
            det_counts_by_m,
            density_by_m,
            float(scale),
            model,
            cop_pipe,
            tmp_dir,
        )
        if _hb_rescued:
            density_by_m = _compute_measure_density_metrics(
                job, staves_matched, anchors_by_m, det_counts_by_m, raw_im
            )
    rec_tier, tier_reason = classify_unit_density_tier(job, density_by_m)

    measures_out: list[dict[str, Any]] = []
    for mi, (mx0, mx1) in enumerate(job.measure_boxes):
        gm = job.global_m_start + mi
        measures_out.append({
            "global_m": gm,
            "bar_in_system": mi + 1,
            "x0_clean": round(mx0 - job.clean_bbox_px[0], 1),
            "x1_clean": round(mx1 - job.clean_bbox_px[0], 1),
            "anchors": anchors_by_m.get(gm) or [],
            "density": density_by_m.get(gm) or {},
        })

    eff_ranges_fresh = _precision_win_ranges_for_unit(job, max_bars_per_window, rec_tier, density_by_m)
    eff_cap_fresh = (
        (eff_ranges_fresh[0][1] - eff_ranges_fresh[0][0] + 1)
        if (eff_ranges_fresh and rec_tier == "dense")
        else (max_bars_per_window if rec_tier == "dense" else None)
    )
    reading_windows = (
        []
        if rec_tier == "skip"
        else _render_zoomed_reading_windows(
            job,
            staves_matched,
            anchors_by_m,
            zoom_clean_dir,
            anchored_dir,
            win_ranges_override=eff_ranges_fresh,
            hide_anchor_boxes=hide_anch_this,
        )
    )
    for rw in reading_windows:
        rw["density_summary"] = _aggregate_window_density(
            rw.get("measures_in_window") or [], density_by_m
        )
        rw["recommended_tier"] = rec_tier

    eco_local_ok = check_strict_local_fastpath(job, measures_out) if rec_tier != "skip" else False

    unit_rec = {
        "unit_key": job.unit_key,
        "page_no": job.page_no,
        "system_idx": job.system_idx,
        "unit_idx": job.unit_idx,
        "draft_mode": draft_mode,
        "density_version": DENSITY_VERSION,
        "window_plan_version": WINDOW_PLAN_VERSION,
        "measure_boxes_sig": cur_mb_sig,
        "max_bars_per_window": eff_cap_fresh,
        "hide_anchor_boxes": hide_anch_this,
        "recommended_tier": rec_tier,
        "tier_reason": tier_reason,
        "eco_local_eligible": eco_local_ok,
        "staves_matched": staves_matched,
        "measures": measures_out,
        "reading_windows": reading_windows,
    }
    return unit_rec, model, cop_pipe, read_revised


_STEP4A_WORKER_MODEL: Any = None
_STEP4A_WORKER_PIPE: Any = None
_STEP4A_WORKER_READ_REVISED: Any = None


def _init_step4a_worker(threads_per_worker: int) -> None:
    """Per-process initializer: pins PyTorch CPU thread count and loads Copista-28m once."""
    global _STEP4A_WORKER_MODEL, _STEP4A_WORKER_PIPE, _STEP4A_WORKER_READ_REVISED
    _ensure_copista_env()
    try:
        import torch

        torch.set_num_threads(max(1, int(threads_per_worker)))
    except Exception:
        pass
    from app.copista_adapter import _get_evidence_model
    from copisteria import pipeline as _cop_pipe
    from copisteria.revise import read_revised as _read_revised

    _STEP4A_WORKER_MODEL = _get_evidence_model()
    _STEP4A_WORKER_PIPE = _cop_pipe
    _STEP4A_WORKER_READ_REVISED = _read_revised


def _run_step4a_worker_job(
    payload: tuple[Step4UnitJob, str, str, str, int | None, bool],
) -> dict[str, Any]:
    job, zoom_clean_s, anchored_s, tmp_s, max_bars_per_window, hide_tab_anchor_boxes = payload
    unit_rec, _, _, _ = _compute_single_step4a_unit(
        job,
        Path(zoom_clean_s),
        Path(anchored_s),
        Path(tmp_s),
        max_bars_per_window=max_bars_per_window,
        hide_tab_anchor_boxes=hide_tab_anchor_boxes,
        expected_slope=None,
        model=_STEP4A_WORKER_MODEL,
        cop_pipe=_STEP4A_WORKER_PIPE,
        read_revised=_STEP4A_WORKER_READ_REVISED,
    )
    return unit_rec


def run_step4a(
    run_dir: Path | str,
    jobs: list[Step4UnitJob],
    *,
    force: bool = False,
    skip_all_rest: bool = False,
    progress_cb: Any = None,
    max_bars_per_window: int | None = None,
    hide_tab_anchor_boxes: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run Step 4a Copista-28m draft extraction and render zoomed fine-reading windows."""
    t0 = time.perf_counter()
    rd = Path(run_dir)
    step4_dir = rd / "step4_omr"
    step4_dir.mkdir(parents=True, exist_ok=True)
    out_path = step4_dir / "step4a_copista.json"
    zoom_clean_dir = step4_dir / "zoom_clean"
    anchored_dir = step4_dir / "anchored"
    tmp_dir = step4_dir / "_tmp_copista"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    layout_run_id = jobs[0].layout_run_id if jobs else ""
    existing = None if force else load_json_if_exists(out_path)
    cached_units: dict[str, dict[str, Any]] = {}
    if (
        isinstance(existing, dict)
        and existing.get("schema_version") == "step4a_v2"
        and existing.get("layout_run_id") == layout_run_id
    ):
        for u in existing.get("units") or []:
            if u.get("unit_key"):
                cached_units[str(u["unit_key"])] = u

    _ensure_copista_env()
    model = None
    cop_pipe = None
    read_revised = None

    results_by_idx: dict[int, dict[str, Any]] = {}
    computed_count = 0
    reused_count = 0
    resliced_any = False
    total_jobs = len(jobs)
    done_count = 0

    def _emit_4a(done_n: int, j_obj: Step4UnitJob) -> None:
        if progress_cb is not None:
            try:
                progress_cb(done_n, total_jobs, j_obj.label_zh or j_obj.canonical_instrument or j_obj.unit_key)
            except Exception:
                pass

    _dirty_4a = False
    _units_since_flush = 0
    _last_flush_t = time.perf_counter()

    def _flush_step4a_checkpoint() -> None:
        nonlocal _dirty_4a, _units_since_flush, _last_flush_t
        atomic_write_json(
            out_path,
            {
                "schema_version": "step4a_v2",
                "layout_run_id": layout_run_id,
                "units": list(cached_units.values()),
            },
            compact=True,
        )
        _dirty_4a = False
        _units_since_flush = 0
        _last_flush_t = time.perf_counter()

    # Pass 1: resolve cached units, fast re-slices, skip_all_rest, and non-neural drum/tab units immediately
    pending_neural: list[tuple[int, Step4UnitJob]] = []
    for idx_j, job in enumerate(jobs):
        hide_anch_this = _should_hide_anchors_for_unit(job, hide_tab_anchor_boxes)
        cur_mb_sig = _measure_boxes_sig(job)
        if job.unit_key in cached_units:
            cu = cached_units[job.unit_key]
            same_barlines = (cu.get("measure_boxes_sig") == cur_mb_sig)
            density_by_m_c = {
                int(m.get("global_m") or 0): dict(m.get("density") or {})
                for m in (cu.get("measures") or [])
                if m.get("global_m") is not None
            }
            live_tier, live_tier_reason = (
                classify_unit_density_tier(job, density_by_m_c)
                if density_by_m_c
                else (str(cu.get("recommended_tier") or "dense"), str(cu.get("tier_reason") or ""))
            )
            eff_ranges_c = _precision_win_ranges_for_unit(job, max_bars_per_window, live_tier, density_by_m_c)
            eff_cap_for_unit = (
                (eff_ranges_c[0][1] - eff_ranges_c[0][0] + 1)
                if (eff_ranges_c and live_tier == "dense")
                else (max_bars_per_window if live_tier == "dense" else None)
            )
            wins_ok = all(
                Path(rw.get("zoom_clean_path") or "").exists() and Path(rw.get("anchored_path") or "").exists()
                for rw in (cu.get("reading_windows") or [])
            )
            same_win_cap = (
                cu.get("max_bars_per_window") == eff_cap_for_unit
                and bool(cu.get("hide_anchor_boxes", False)) == hide_anch_this
                and str(cu.get("recommended_tier") or "") == live_tier
            )
            if (
                same_barlines
                and wins_ok
                and same_win_cap
                and cu.get("reading_windows") is not None
                and cu.get("density_version") == DENSITY_VERSION
                and cu.get("window_plan_version") == WINDOW_PLAN_VERSION
                and cu.get("recommended_tier")
            ):
                results_by_idx[idx_j] = cu
                reused_count += 1
                done_count += 1
                _emit_4a(done_count, job)
                continue
            # Fast re-slice path: Copista 4a anchors/density already exist, only tier/window-cap/overlay changed
            if (
                same_barlines
                and not same_win_cap
                and cu.get("density_version") == DENSITY_VERSION
                and cu.get("staves_matched") is not None
                and cu.get("measures") is not None
            ):
                rec_tier_c = live_tier
                if rec_tier_c == "skip":
                    cu_new = dict(cu)
                    cu_new["recommended_tier"] = "skip"
                    cu_new["tier_reason"] = live_tier_reason
                    cu_new["max_bars_per_window"] = None
                    cu_new["hide_anchor_boxes"] = hide_anch_this
                    cu_new["reading_windows"] = []
                    results_by_idx[idx_j] = cu_new
                    cached_units[job.unit_key] = cu_new
                    reused_count += 1
                    resliced_any = True
                    done_count += 1
                    _emit_4a(done_count, job)
                    continue
                anchors_by_m_c = {
                    int(m.get("global_m") or 0): list(m.get("anchors") or [])
                    for m in (cu.get("measures") or [])
                    if m.get("global_m") is not None
                }
                rw_new = _render_zoomed_reading_windows(
                    job,
                    cu.get("staves_matched") or [],
                    anchors_by_m_c,
                    zoom_clean_dir,
                    anchored_dir,
                    win_ranges_override=eff_ranges_c,
                    hide_anchor_boxes=hide_anch_this,
                )
                for rw in rw_new:
                    rw["density_summary"] = _aggregate_window_density(
                        rw.get("measures_in_window") or [], density_by_m_c
                    )
                    rw["recommended_tier"] = rec_tier_c
                cu_new = dict(cu)
                cu_new["recommended_tier"] = rec_tier_c
                cu_new["tier_reason"] = live_tier_reason
                cu_new["window_plan_version"] = WINDOW_PLAN_VERSION
                cu_new["max_bars_per_window"] = eff_cap_for_unit
                cu_new["hide_anchor_boxes"] = hide_anch_this
                cu_new["reading_windows"] = rw_new
                results_by_idx[idx_j] = cu_new
                cached_units[job.unit_key] = cu_new
                reused_count += 1
                resliced_any = True
                done_count += 1
                _emit_4a(done_count, job)
                continue

        if skip_all_rest and job.all_rest and job.unit_trust != "weak" and not (bool(getattr(job, "band_extension", False)) and int(job.unit_idx) == 1):
            skip_staves = [
                {
                    "staff_local_idx": st.staff_local_idx,
                    "staff_id": st.staff_id,
                    "copista_staff_idx": None,
                    "y0_clean": round(st.y0 - job.clean_bbox_px[1], 2),
                    "y1_clean": round(st.y1 - job.clean_bbox_px[1], 2),
                    "sp": round(st.sp, 2),
                    "prior_clef": st.clef,
                    "prior_fifths": st.key_fifths,
                    "detected_clef": None,
                    "clef_events": [],
                }
                for st in job.staves
            ]
            skip_im = Image.open(job.clean_path).convert("L") if job.clean_path.exists() else None
            skip_density = _compute_measure_density_metrics(job, skip_staves, {}, {}, skip_im)
            unit_rec = {
                "unit_key": job.unit_key,
                "page_no": job.page_no,
                "system_idx": job.system_idx,
                "unit_idx": job.unit_idx,
                "draft_mode": "skipped_all_rest",
                "density_version": DENSITY_VERSION,
                "window_plan_version": WINDOW_PLAN_VERSION,
                "measure_boxes_sig": cur_mb_sig,
                "recommended_tier": "skip",
                "tier_reason": "step2_all_rest",
                "staves_matched": skip_staves,
                "measures": [
                    {
                        "global_m": job.global_m_start + mi,
                        "bar_in_system": mi + 1,
                        "x0_clean": round(mx0 - job.clean_bbox_px[0], 1),
                        "x1_clean": round(mx1 - job.clean_bbox_px[0], 1),
                        "anchors": [],
                        "density": skip_density.get(job.global_m_start + mi) or {},
                    }
                    for mi, (mx0, mx1) in enumerate(job.measure_boxes)
                ],
                "reading_windows": [],
            }
            results_by_idx[idx_j] = unit_rec
            cached_units[job.unit_key] = unit_rec
            computed_count += 1
            _dirty_4a = True
            done_count += 1
            _emit_4a(done_count, job)
            continue

        if is_drum_kit_job(job) or is_tab_only_job(job):
            unit_rec, model, cop_pipe, read_revised = _compute_single_step4a_unit(
                job,
                zoom_clean_dir,
                anchored_dir,
                tmp_dir,
                max_bars_per_window=max_bars_per_window,
                hide_tab_anchor_boxes=hide_tab_anchor_boxes,
                expected_slope=None,
                model=model,
                cop_pipe=cop_pipe,
                read_revised=read_revised,
            )
            results_by_idx[idx_j] = unit_rec
            cached_units[job.unit_key] = unit_rec
            computed_count += 1
            _dirty_4a = True
            done_count += 1
            _emit_4a(done_count, job)
            continue

        pending_neural.append((idx_j, job))

    # Pass 2: run Copista-28m neural units (multi-process CPU pool for >=6 units, sequential otherwise)
    workers_used = 1
    if pending_neural:
        n_workers, threads_per_worker = _choose_step4a_workers(len(pending_neural))
        remaining_seq: list[tuple[int, Step4UnitJob]] = []
        if n_workers >= 2:
            from concurrent.futures import ProcessPoolExecutor, as_completed

            workers_used = n_workers
            try:
                with ProcessPoolExecutor(
                    max_workers=n_workers,
                    initializer=_init_step4a_worker,
                    initargs=(threads_per_worker,),
                ) as pool:
                    fut_map = {
                        pool.submit(
                            _run_step4a_worker_job,
                            (
                                job,
                                str(zoom_clean_dir),
                                str(anchored_dir),
                                str(tmp_dir),
                                max_bars_per_window,
                                hide_tab_anchor_boxes,
                            ),
                        ): (idx_j, job)
                        for idx_j, job in pending_neural
                    }
                    for fut in as_completed(fut_map):
                        idx_j, job = fut_map[fut]
                        try:
                            unit_rec = fut.result()
                        except Exception as _e_w:  # noqa: BLE001
                            print(
                                f"[step4a] 并行子进程处理 {job.unit_key} 失败，回退主进程重试："
                                f"{type(_e_w).__name__}: {_e_w}"
                            )
                            remaining_seq.append((idx_j, job))
                            continue
                        results_by_idx[idx_j] = unit_rec
                        cached_units[job.unit_key] = unit_rec
                        computed_count += 1
                        _dirty_4a = True
                        _units_since_flush += 1
                        done_count += 1
                        _emit_4a(done_count, job)
                        if _units_since_flush >= 4 or (time.perf_counter() - _last_flush_t) >= 5.0:
                            _flush_step4a_checkpoint()
            except Exception as _e_pool:  # noqa: BLE001
                print(
                    f"[step4a] 多进程池启动失败，自动回退单进程模式：{type(_e_pool).__name__}: {_e_pool}"
                )
                workers_used = 1
                remaining_seq = [(idx_j, job) for idx_j, job in pending_neural if idx_j not in results_by_idx]
        else:
            remaining_seq = pending_neural

        for idx_j, job in remaining_seq:
            _p_slopes = [
                float(_sm_p["y0_slope"])
                for _u_p in results_by_idx.values()
                if int(_u_p.get("page_no") or 0) == int(job.page_no)
                for _sm_p in (_u_p.get("staves_matched") or [])
                if isinstance(_sm_p, dict)
                and _sm_p.get("y0_slope") is not None
                and int(_sm_p.get("staff_lines") or 5) == 5
            ]
            _exp_slope = float(np.median(_p_slopes)) if len(_p_slopes) >= 3 else None
            unit_rec, model, cop_pipe, read_revised = _compute_single_step4a_unit(
                job,
                zoom_clean_dir,
                anchored_dir,
                tmp_dir,
                max_bars_per_window=max_bars_per_window,
                hide_tab_anchor_boxes=hide_tab_anchor_boxes,
                expected_slope=_exp_slope,
                model=model,
                cop_pipe=cop_pipe,
                read_revised=read_revised,
            )
            results_by_idx[idx_j] = unit_rec
            cached_units[job.unit_key] = unit_rec
            computed_count += 1
            _dirty_4a = True
            _units_since_flush += 1
            done_count += 1
            _emit_4a(done_count, job)
            if _units_since_flush >= 4 or (time.perf_counter() - _last_flush_t) >= 5.0:
                _flush_step4a_checkpoint()

    units_out: list[dict[str, Any]] = [results_by_idx[i] for i in range(len(jobs)) if i in results_by_idx]

    _jobs_by_uk_4a = {j.unit_key: j for j in jobs}
    _s2_meta_4a = (load_json_if_exists(Path(run_dir) / "step2_roster.json") or {}).get("metadata") or {}
    _score_mode_4a = str(_s2_meta_4a.get("score_mode") or "transposing")
    _uses_ks_4a = bool(_s2_meta_4a.get("uses_key_signatures", True))
    try:
        _ks_clef_reconciled_4a = _reconcile_page_key_and_clef_consensus(
            units_out,
            _jobs_by_uk_4a,
            zoom_clean_dir,
            anchored_dir,
            score_mode=_score_mode_4a,
            uses_key_signatures=_uses_ks_4a,
        )
    except Exception as _e_reconcile_4a:  # noqa: BLE001
        print(
            "[step4a] key/clef 复核已跳过（本页触发 index 越界）："
            f"{type(_e_reconcile_4a).__name__}: {_e_reconcile_4a}"
        )
        _ks_clef_reconciled_4a = False
    if _ks_clef_reconciled_4a:
        _dirty_4a = True

    if _dirty_4a or resliced_any:
        _flush_step4a_checkpoint()

    try:
        tmp_dir.rmdir()
    except OSError:
        pass

    elapsed = round(time.perf_counter() - t0, 2)
    final_doc = {
        "schema_version": "step4a_v2",
        "layout_run_id": layout_run_id,
        "units": units_out,
    }
    tier_counts = {"skip": 0, "simple": 0, "dense": 0}
    for u in units_out:
        t_k = str(u.get("recommended_tier") or "dense")
        tier_counts[t_k] = tier_counts.get(t_k, 0) + 1
    stats = {
        "units_total": len(units_out),
        "units_computed": computed_count,
        "units_reused": reused_count,
        "workers_used": workers_used,
        "tier_counts": tier_counts,
        "reading_windows_total": sum(len(u.get("reading_windows") or []) for u in units_out),
        "anchors_total": sum(len(m.get("anchors") or []) for u in units_out for m in (u.get("measures") or [])),
        "elapsed_sec": elapsed,
    }
    return final_doc, stats
