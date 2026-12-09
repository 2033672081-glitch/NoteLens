"""Empirically calibrated visual cropping, outer-margin R2 note-index rulers,
standard symbol reference strips, and 2D corridor/articulation ink sentinels
for WorkBuddy / DeepSeek OMR verification.

Calibrated empirical parameters (Ravel Jeux d'eau A/B/C/D & R1/R2 benchmarks):
- Level C (single-beat full-staff height, sp ~= 38px): 92% overall detail accuracy,
  83% plain rest accuracy, 100% (2/2) dense 32nd-rest accuracy with top reference strip.
- Level D (stripped corridor strips): ONLY for non-note outer marks (top 8va dashed
  line / bottom full-width hairpin < >). Never strip staves for notes/beams/rests.
- R2 outer-margin RH#/LH# note-index ruler: eliminates long-bar counting collapse on
  10-28 note dense bars (80% exact endpoint hit vs 70% plain).
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont

TARGET_LEVEL_C_SP: float = 38.0
_ASSETS_REF_DIR = Path(__file__).resolve().parent.parent / "assets" / "symbol_refs"

_TYPE_TO_QUARTERS: dict[str, float] = {
    "whole": 4.0,
    "half": 2.0,
    "quarter": 1.0,
    "eighth": 0.5,
    "16th": 0.25,
    "32nd": 0.125,
    "64th": 0.0625,
    "128th": 0.03125,
}


def _load_ui_font(sz: int, bold: bool = True) -> Any:
    cands = (
        [
            r"C:\Windows\Fonts\msyhbd.ttc",
            r"C:\Windows\Fonts\arialbd.ttf",
            r"C:\Windows\Fonts\msyh.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for fp in cands:
        if os.path.isfile(fp):
            try:
                return ImageFont.truetype(fp, sz)
            except Exception:
                continue
    return ImageFont.load_default()


def load_symbol_ref_strip(ref_kind: str, target_width: int) -> Image.Image | None:
    """Load bundled static standard symbol reference card (zero runtime font dependency)
    and scale smoothly to `target_width`."""
    fname_map = {
        "rest": "rest_ref_strip.png",
        "articulation": "articulation_ref_strip.png",
    }
    fname = fname_map.get(str(ref_kind or "").strip().lower())
    if not fname:
        return None
    p = _ASSETS_REF_DIR / fname
    if not p.is_file():
        return None
    try:
        ref = Image.open(p).convert("RGB")
        tw = max(480, int(target_width))
        if ref.width != tw:
            nh = max(80, int(round(ref.height * (tw / float(ref.width)))))
            ref = ref.resize((tw, nh), Image.Resampling.LANCZOS)
        return ref
    except Exception:
        return None


def crop_level_c_staff(
    src_im: Image.Image,
    x0: float,
    x1: float,
    staff_y0: float,
    staff_y1: float,
    sp: float,
    *,
    target_sp: float = TARGET_LEVEL_C_SP,
    y_up_sp: float = 4.2,
    y_dn_sp: float = 4.2,
    corridor_top_limit: int | None = None,
    corridor_bot_limit: int | None = None,
    min_width: int = 600,
    max_width: int = 1280,
    ref_kind: str | None = None,
    header_text: str | None = None,
) -> tuple[Image.Image, float]:
    """Crop a single-staff region at calibrated Level C resolution (sp ~= 38px),
    keeping full 5-line staff + ledger lines + beams + slurs intact, optionally
    compositing a top standard symbol reference strip into the SAME image."""
    W, H = src_im.size
    sp_f = max(6.0, float(sp))
    ix0 = max(0, min(W - 8, int(round(x0))))
    ix1 = max(ix0 + 8, min(W, int(round(x1))))

    lim_top = max(0, int(corridor_top_limit)) if corridor_top_limit is not None else 0
    lim_bot = min(H, int(corridor_bot_limit)) if corridor_bot_limit is not None else H
    iy0 = max(lim_top, int(round(staff_y0 - y_up_sp * sp_f)))
    iy1 = min(lim_bot, int(round(staff_y1 + y_dn_sp * sp_f)))

    # Auto-expand slightly inside corridor limits if dark ink (high ledger lines / slurs / beams)
    # extends beyond default +/- 4.2*sp, without leaking into neighboring staves.
    gray_band = np.asarray(src_im.crop((ix0, lim_top, ix1, lim_bot)).convert("L"), dtype=np.uint8)
    if gray_band.size > 0:
        row_ink = (gray_band < 185).sum(axis=1)
        active = np.flatnonzero(row_ink >= 2)
        if active.size > 0:
            pad_y = max(4, int(round(0.6 * sp_f)))
            ink_y0 = max(lim_top, lim_top + int(active[0]) - pad_y)
            ink_y1 = min(lim_bot, lim_top + int(active[-1]) + pad_y + 1)
            # Only expand up to 6.5*sp above/below staff lines so adjacent staves don't bleed in
            iy0 = max(lim_top, min(iy0, max(int(round(staff_y0 - 6.5 * sp_f)), ink_y0)))
            iy1 = min(lim_bot, max(iy1, min(int(round(staff_y1 + 6.5 * sp_f)), ink_y1)))

    if iy1 <= iy0 + 12:
        iy0, iy1 = max(0, lim_top), min(H, max(lim_top + 16, lim_bot))

    crop = src_im.crop((ix0, iy0, ix1, iy1)).convert("RGB")
    raw_scale = float(target_sp) / sp_f
    scale = max(1.0, min(3.6, raw_scale))
    # Cap width at max_width while preserving high sp
    if crop.width * scale > max_width:
        scale = max(1.0, float(max_width) / max(1.0, float(crop.width)))
    nw = max(16, int(round(crop.width * scale)))
    nh = max(16, int(round(crop.height * scale)))
    eff_sp = round(sp_f * scale, 1)

    out_im = crop.resize((nw, nh), Image.Resampling.LANCZOS)
    out_im = ImageEnhance.Contrast(out_im).enhance(1.15)

    # Pad width to >= min_width when attaching a reference strip so 3/4-column cards stay crisp
    need_w = max(out_im.width, min_width if ref_kind else 0)
    if need_w > out_im.width:
        padded = Image.new("RGB", (need_w, out_im.height), (255, 255, 255))
        padded.paste(out_im, ((need_w - out_im.width) // 2, 0))
        out_im = padded

    top_parts: list[Image.Image] = []
    if header_text:
        hdr_h = 30
        hdr_im = Image.new("RGB", (out_im.width, hdr_h), (20, 30, 48))
        dr_h = ImageDraw.Draw(hdr_im)
        f_h = _load_ui_font(15, bold=True)
        dr_h.text((10, 5), str(header_text)[:96], fill=(255, 255, 255), font=f_h)
        top_parts.append(hdr_im)

    if ref_kind:
        ref_im = load_symbol_ref_strip(ref_kind, out_im.width)
        if ref_im is not None:
            top_parts.append(ref_im)

    if top_parts:
        tot_h = sum(p.height for p in top_parts) + out_im.height
        comb = Image.new("RGB", (out_im.width, tot_h), (255, 255, 255))
        cy = 0
        for part in top_parts:
            comb.paste(part, (0, cy))
            cy += part.height
        comb.paste(out_im, (0, cy))
        out_im = comb

    return out_im, eff_sp


def _event_quarters(ev: dict[str, Any]) -> float:
    base = _TYPE_TO_QUARTERS.get(str(ev.get("type") or "").strip().lower(), 0.0)
    if base <= 0.0:
        return 0.0
    dots = int(ev.get("dots") or 0)
    if dots == 1:
        base *= 1.5
    elif dots == 2:
        base *= 1.75
    tup = ev.get("tuplet")
    if isinstance(tup, dict):
        act = int(tup.get("actual") or 0)
        nor = int(tup.get("normal") or 0)
        if act > 0 and nor > 0:
            base *= float(nor) / float(act)
    return base


def build_whole_bar_c_sweep_ranges(
    bar_x0: float,
    bar_x1: float,
    sp: float,
    *,
    overlap_frac: float = 0.25,
    max_tiles: int = 4,
) -> list[dict[str, Any]]:
    """Tier-2 fallback: partition the ENTIRE measure width into 2-4 overlapping Level C
    slices (25% horizontal overlap) so 100% of pixels are covered with zero blind spots."""
    bar_w = max(1.0, float(bar_x1) - float(bar_x0))
    sp_f = max(6.0, float(sp))
    # Target ~15*sp per tile so at target_sp=38px the tile is ~570-750px wide
    ideal_w = max(12.0 * sp_f, min(20.0 * sp_f, bar_w))
    if bar_w <= ideal_w * 1.15:
        n_tiles = 1
    else:
        step_est = ideal_w * (1.0 - overlap_frac)
        n_tiles = max(2, min(int(max_tiles), int(math.ceil((bar_w - ideal_w) / max(1.0, step_est))) + 1))

    if n_tiles == 1:
        return [{
            "x0": float(bar_x0) - 2.0 * sp_f,
            "x1": float(bar_x1) + 2.0 * sp_f,
            "reason": "whole_bar_c_sweep",
            "label": "全小节 C 档 (1/1)",
            "attach_rest_ref": False,
        }]

    # Exact tile width solving: tile_w + (n - 1) * tile_w * (1 - ov) = bar_w
    ov = max(0.15, min(0.35, float(overlap_frac)))
    tile_w = bar_w / (1.0 + (n_tiles - 1) * (1.0 - ov))
    step = tile_w * (1.0 - ov)
    out: list[dict[str, Any]] = []
    for i in range(n_tiles):
        tx0 = float(bar_x0) + i * step
        tx1 = float(bar_x1) if i == n_tiles - 1 else (tx0 + tile_w)
        out.append({
            "x0": tx0 - 1.5 * sp_f,
            "x1": tx1 + 1.5 * sp_f,
            "reason": "whole_bar_c_sweep",
            "label": f"全小节重叠 C 档 ({i + 1}/{n_tiles})",
            "attach_rest_ref": False,
        })
    return out


def locate_suspect_x_ranges_for_measure(
    bar_x0: float,
    bar_x1: float,
    sp: float,
    anchors: list[dict[str, Any]],
    saved_measure: dict[str, Any] | None,
    *,
    focus_staff: int | None = None,
    guard_categories: list[str] | set[str] | None = None,
    target_beat: int | None = None,
    note_range: tuple[int, int] | None = None,
    x_frac: tuple[float, float] | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    """Tier-1 deterministic localizer using REAL pixel coordinates (beam groups,
    opposite-hand alignment, rest-group anomalies, gap detection — NEVER bar_w/4).

    Returns `(ranges, is_high_confidence)`.
    When `is_high_confidence` is False, caller should fall back to
    `build_whole_bar_c_sweep_ranges` for 100% overlapping coverage.
    """
    sp_f = max(6.0, float(sp))
    bar_w = max(1.0, float(bar_x1) - float(bar_x0))
    pad = 3.0 * sp_f

    # Explicit user/agent manual zoom coordinates (for budgeted `zoom` CLI)
    if x_frac is not None:
        lo_f = max(0.0, min(0.95, float(x_frac[0])))
        hi_f = max(lo_f + 0.05, min(1.0, float(x_frac[1])))
        return ([{
            "x0": float(bar_x0) + lo_f * bar_w - 1.5 * sp_f,
            "x1": float(bar_x0) + hi_f * bar_w + 1.5 * sp_f,
            "staff": focus_staff or 1,
            "reason": "manual_x_frac",
            "label": f"定点 C 档 ({int(lo_f*100)}%-{int(hi_f*100)}%)",
            "attach_rest_ref": False,
        }], True)

    # Sort staff anchors by x
    anc_by_staff: dict[int, list[dict[str, Any]]] = {1: [], 2: []}
    for a in (anchors or []):
        if not isinstance(a, dict) or a.get("cx_clean") is None:
            continue
        st = int(a.get("staff") or 1)
        anc_by_staff.setdefault(st, []).append(a)
    for st in anc_by_staff:
        anc_by_staff[st].sort(key=lambda d: float(d.get("cx_clean") or 0.0))

    if note_range is not None:
        st_q = int(focus_staff or 1)
        st_ancs = anc_by_staff.get(st_q) or []
        lo_i = max(0, int(note_range[0]) - 1)
        hi_i = min(len(st_ancs) - 1, int(note_range[1]) - 1)
        if st_ancs and lo_i <= hi_i:
            xs = [float(st_ancs[k]["cx_clean"]) for k in range(lo_i, hi_i + 1)]
            return ([{
                "x0": min(xs) - pad,
                "x1": max(xs) + pad,
                "staff": st_q,
                "reason": "manual_note_range",
                "label": f"S{st_q} 音符 #{lo_i + 1}-#{hi_i + 1} C 档",
                "attach_rest_ref": False,
            }], True)

    if target_beat is not None and target_beat >= 1:
        # Locate beat using saved events' cumulative quarter positions aligned to anchors,
        # falling back to opposite-hand anchors before bar fractions.
        st_q = int(focus_staff or 1)
        b_lo = float(target_beat - 1)
        b_hi = float(target_beat)
        found_xs: list[float] = []
        if isinstance(saved_measure, dict):
            for v in (saved_measure.get("voices") or []):
                v_num = int(v.get("voice") or 1)
                v_st = 2 if v_num >= 5 else 1
                if v_st != st_q:
                    continue
                st_ancs = anc_by_staff.get(st_q) or []
                cur_q = 0.0
                n_idx = 0
                for ev in (v.get("events") or []):
                    if not isinstance(ev, dict) or ev.get("grace"):
                        continue
                    is_chord = bool(ev.get("chord"))
                    q_len = 0.0 if is_chord else _event_quarters(ev)
                    if not is_chord:
                        if cur_q < b_hi - 1e-4 and cur_q + max(q_len, 1e-4) > b_lo + 1e-4:
                            if ev.get("kind") == "note" and n_idx < len(st_ancs):
                                found_xs.append(float(st_ancs[n_idx]["cx_clean"]))
                        if ev.get("kind") == "note":
                            n_idx += 1
                        cur_q += q_len
        if found_xs:
            return ([{
                "x0": min(found_xs) - pad,
                "x1": max(found_xs) + pad,
                "staff": st_q,
                "reason": "manual_beat",
                "label": f"S{st_q} 第 {target_beat} 拍 C 档",
                "attach_rest_ref": False,
            }], True)
        # Fallback: proportional within bar using total beats
        tot_b = 4.0
        if isinstance(saved_measure, dict) and isinstance(saved_measure.get("time_sig"), str):
            try:
                num_s, den_s = saved_measure["time_sig"].split("/")
                tot_b = max(1.0, float(num_s) * (4.0 / float(den_s)))
            except Exception:
                tot_b = 4.0
        f0 = max(0.0, (target_beat - 1) / tot_b)
        f1 = min(1.0, target_beat / tot_b)
        return ([{
            "x0": float(bar_x0) + f0 * bar_w - pad,
            "x1": float(bar_x0) + f1 * bar_w + pad,
            "staff": st_q,
            "reason": "manual_beat_fallback",
            "label": f"S{st_q} 第 {target_beat} 拍区域 C 档",
            "attach_rest_ref": False,
        }], True)

    # Automatic error localization for cmd_save failures
    cats = {str(c) for c in (guard_categories or ())}
    suspects: list[dict[str, Any]] = []

    if isinstance(saved_measure, dict):
        for v in (saved_measure.get("voices") or []):
            if not isinstance(v, dict):
                continue
            v_num = int(v.get("voice") or 1)
            v_st = 2 if v_num >= 5 else 1
            if focus_staff is not None and v_st != focus_staff:
                continue
            st_ancs = anc_by_staff.get(v_st) or []
            evs = [e for e in (v.get("events") or []) if isinstance(e, dict) and not e.get("grace") and not e.get("chord")]
            if not evs:
                continue

            # Map each primary note event to its best x coordinate
            ev_xs: list[float | None] = []
            ni = 0
            for ev in evs:
                if ev.get("kind") == "note" and ni < len(st_ancs):
                    ev_xs.append(float(st_ancs[ni]["cx_clean"]))
                    ni += 1
                else:
                    ev_xs.append(None)
            # Interpolate rest x coordinates from adjacent note anchors
            for idx, ev in enumerate(evs):
                if ev_xs[idx] is None:
                    prev_x = next((ev_xs[k] for k in range(idx - 1, -1, -1) if ev_xs[k] is not None), None)
                    next_x = next((ev_xs[k] for k in range(idx + 1, len(evs)) if ev_xs[k] is not None), None)
                    if prev_x is not None and next_x is not None:
                        ev_xs[idx] = 0.5 * (prev_x + next_x)
                    elif next_x is not None:
                        ev_xs[idx] = max(float(bar_x0) + sp_f, next_x - 2.2 * sp_f)
                    elif prev_x is not None:
                        ev_xs[idx] = min(float(bar_x1) - sp_f, prev_x + 2.2 * sp_f)

            # Group into independent beam / rhythmic subgroups (split when beam breaks or quarter+ note occurs)
            groups: list[list[int]] = []
            cur_g: list[int] = []
            for idx, ev in enumerate(evs):
                t_s = str(ev.get("type") or "").strip().lower()
                is_short = t_s in ("eighth", "16th", "32nd", "64th")
                if ev.get("kind") == "rest" and is_short:
                    if cur_g:
                        groups.append(cur_g)
                    cur_g = [idx]
                elif is_short:
                    cur_g.append(idx)
                    # If beam explicitly ends on a note, close group
                    bm = str(ev.get("beam") or "").strip().lower()
                    if bm in ("end", "stop"):
                        groups.append(cur_g)
                        cur_g = []
                else:
                    if cur_g:
                        groups.append(cur_g)
                        cur_g = []
                    groups.append([idx])
            if cur_g:
                groups.append(cur_g)

            # Inspect each group independently for anomalies:
            # 1) hallucinated tuplet (actual not in {3,6} or guard fired)
            # 2) non-dyadic beam-group duration (e.g. 5/32, 7/32, 3/16 with 32nds)
            # 3) short rest followed by 16th/32nd group where rest hook count is error-prone
            dyadic_targets = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0)
            for gi, g_idxs in enumerate(groups):
                g_evs = [evs[k] for k in g_idxs]
                g_xs = [ev_xs[k] for k in g_idxs if ev_xs[k] is not None]
                if not g_xs:
                    continue
                g_q = sum(_event_quarters(e) for e in g_evs)
                has_tup = any(isinstance(e.get("tuplet"), dict) for e in g_evs)
                has_short_rest = any(
                    e.get("kind") == "rest" and str(e.get("type") or "").lower() in ("eighth", "16th", "32nd")
                    for e in g_evs
                )
                has_32nd = any(str(e.get("type") or "").lower() in ("32nd", "64th") for e in g_evs)
                near_dyadic = any(abs(g_q - d) < 1e-3 for d in dyadic_targets)

                hit_reason = ""
                if has_tup and ("hallucinated_unprinted_tuplet_hard" in cats or any(int((e.get("tuplet") or {}).get("actual") or 0) in (5, 7) for e in g_evs)):
                    hit_reason = "suspect_tuplet"
                elif (not near_dyadic) and len(g_evs) >= 2:
                    hit_reason = "non_dyadic_group"
                elif has_short_rest and has_32nd and ("rest_duration_drift" in cats or not near_dyadic):
                    hit_reason = "rest_32nd_check"

                if hit_reason:
                    gx0 = max(float(bar_x0) - 1.5 * sp_f, min(g_xs) - pad)
                    gx1 = min(float(bar_x1) + 1.5 * sp_f, max(g_xs) + pad)
                    # Keep width reasonable for Level C (at least 10*sp so full beat context shows)
                    if gx1 - gx0 < 10.0 * sp_f:
                        mid = 0.5 * (gx0 + gx1)
                        gx0 = max(float(bar_x0) - 1.5 * sp_f, mid - 5.0 * sp_f)
                        gx1 = min(float(bar_x1) + 1.5 * sp_f, mid + 5.0 * sp_f)
                    suspects.append({
                        "x0": gx0,
                        "x1": gx1,
                        "staff": v_st,
                        "reason": hit_reason,
                        "label": f"S{v_st} 第{gi + 1}音群 C 档 ({hit_reason})",
                        "attach_rest_ref": bool(has_short_rest),
                    })

    # Also check abnormal horizontal gap vs opposite-hand anchors (missed whole note/rest group!)
    if anc_by_staff.get(1) and anc_by_staff.get(2):
        for target_st, opp_st in ((1, 2), (2, 1)):
            if focus_staff is not None and target_st != focus_staff:
                continue
            t_xs = [float(a["cx_clean"]) for a in anc_by_staff[target_st]]
            o_xs = [float(a["cx_clean"]) for a in anc_by_staff[opp_st]]
            if len(t_xs) < 2 or len(o_xs) < 2:
                continue
            for ox in o_xs:
                # If opposite hand has a clear beat anchor with NO target-staff anchor within 4.5*sp
                if min(abs(tx - ox) for tx in t_xs) > 4.8 * sp_f:
                    suspects.append({
                        "x0": max(float(bar_x0) - sp_f, ox - 5.5 * sp_f),
                        "x1": min(float(bar_x1) + sp_f, ox + 5.5 * sp_f),
                        "staff": target_st,
                        "reason": "opposite_hand_gap",
                        "label": f"S{target_st} 缺口复核 C 档",
                        "attach_rest_ref": True,
                    })
                    break

    # Merge heavily overlapping suspects on the same staff
    merged: list[dict[str, Any]] = []
    for sp_item in sorted(suspects, key=lambda d: (int(d.get("staff") or 1), float(d["x0"]))):
        if merged and merged[-1]["staff"] == sp_item["staff"] and sp_item["x0"] <= merged[-1]["x1"] - 2.0 * sp_f:
            merged[-1]["x1"] = max(merged[-1]["x1"], sp_item["x1"])
            merged[-1]["attach_rest_ref"] = bool(merged[-1]["attach_rest_ref"] or sp_item["attach_rest_ref"])
        else:
            merged.append(sp_item)

    if 1 <= len(merged) <= 2:
        return merged, True
    if len(merged) > 2:
        # Too many localized suspects -> whole-bar sweep is cleaner and guarantees coverage
        return merged[:2], False
    return [], False


def render_level_c_fix_views(
    clean_path: Path | str,
    measure_boxes: list[tuple[float, float]],
    clean_x0_page: float,
    clean_y0_page: float,
    global_m_start: int,
    staves_matched: list[dict[str, Any]],
    anchors_by_m: dict[int, list[dict[str, Any]]],
    saved_by_m: dict[int, dict[str, Any]],
    out_dir: Path,
    *,
    failing_gms: list[int],
    attempt_num: int = 1,
    guard_categories: list[str] | set[str] | None = None,
    unit_key: str = "unit",
) -> list[dict[str, Any]]:
    """Render empirically calibrated Level C (sp ~= 38px) fix views for failing measures:
    - Attempt 1 with high-confidence Tier-1 localization: 1-2 targeted single-beat Level C crops
      (with bundled top rest reference strip ONLY when a short rest is inside the suspect group).
    - Ambiguous localization OR Attempt >= 2: automatic Tier-2 overlapping whole-bar Level C sweep
      (3-4 tiles with 25% overlap) guaranteeing 100% pixel coverage with zero blind spots.
    """
    src_p = Path(clean_path)
    if not src_p.is_file() or not failing_gms or not staves_matched:
        return []

    out_dir.mkdir(parents=True, exist_ok=True)
    src_im = Image.open(src_p).convert("RGB")
    W, H = src_im.size

    # Build staff vertical bounds in clean_path coordinates
    st_info: dict[int, tuple[float, float, float]] = {}
    for idx, st in enumerate(staves_matched, start=1):
        sn = int(st.get("staff") or idx)
        sp_s = float(st.get("sp") or 10.0)
        sy0 = float(st.get("y0_clean") if st.get("y0_clean") is not None else (float(st.get("y0") or 0.0) - clean_y0_page))
        sy1 = float(st.get("y1_clean") if st.get("y1_clean") is not None else (float(st.get("y1") or (sy0 + 4 * sp_s)) - clean_y0_page))
        st_info[sn] = (sy0, sy1, max(6.0, sp_s))

    def _corridor_limits(sn: int) -> tuple[int, int]:
        sy0, sy1, sp_s = st_info[sn]
        top_lim = 0
        bot_lim = H
        if sn == 1 and 2 in st_info:
            bot_lim = min(H, int(round(0.5 * (sy1 + st_info[2][0]) + 1.2 * sp_s)))
        elif sn == 2 and 1 in st_info:
            top_lim = max(0, int(round(0.5 * (st_info[1][1] + sy0) - 1.2 * sp_s)))
        return top_lim, bot_lim

    cats = {str(c) for c in (guard_categories or ())}
    out_recs: list[dict[str, Any]] = []

    for gm in failing_gms:
        mi = int(gm) - int(global_m_start)
        if mi < 0 or mi >= len(measure_boxes):
            continue
        bx0 = max(0.0, float(measure_boxes[mi][0]) - float(clean_x0_page))
        bx1 = min(float(W), float(measure_boxes[mi][1]) - float(clean_x0_page))
        if bx1 <= bx0 + 12:
            continue

        m_ancs = anchors_by_m.get(gm) or []
        m_saved = saved_by_m.get(gm)
        # Default focus staff: if LH guard fired -> staff 2, else staff 1 (or whichever has suspects)
        pref_staff: int | None = 2 if "lh_voice_all_notes_on_staff1_hard" in cats else None

        suspects, high_conf = locate_suspect_x_ranges_for_measure(
            bx0,
            bx1,
            st_info.get(pref_staff or 1, next(iter(st_info.values())))[2],
            m_ancs,
            m_saved,
            focus_staff=pref_staff,
            guard_categories=cats,
        )

        # Tier-2 fallback on ambiguous localization or attempt >= 2
        if (not high_conf) or int(attempt_num) >= 2:
            st_use = pref_staff if (pref_staff in st_info) else (1 if 1 in st_info else next(iter(st_info.keys())))
            sy0, sy1, sp_s = st_info[st_use]
            sweep = build_whole_bar_c_sweep_ranges(bx0, bx1, sp_s, overlap_frac=0.25, max_tiles=4)
            # Attach rest reference strip if this measure has short rests in saved doc
            has_short_rest_in_bar = False
            if isinstance(m_saved, dict):
                for vv in (m_saved.get("voices") or []):
                    for ee in (vv.get("events") or []):
                        if isinstance(ee, dict) and ee.get("kind") == "rest" and str(ee.get("type") or "").lower() in ("eighth", "16th", "32nd"):
                            has_short_rest_in_bar = True
                            break
            top_lim, bot_lim = _corridor_limits(st_use)
            for ti, sw in enumerate(sweep, start=1):
                hdr = f"M{gm} S{st_use} {sw['label']} (attempt={attempt_num})"
                im_c, eff_sp = crop_level_c_staff(
                    src_im,
                    sw["x0"],
                    sw["x1"],
                    sy0,
                    sy1,
                    sp_s,
                    corridor_top_limit=top_lim,
                    corridor_bot_limit=bot_lim,
                    ref_kind=("rest" if (has_short_rest_in_bar and ti == 1) else None),
                    header_text=hdr,
                )
                fp = out_dir / f"{unit_key}_m{gm:03d}_c_sweep_a{attempt_num}_{ti}.jpg"
                im_c.save(fp, format="JPEG", quality=93, subsampling=0, optimize=True)
                out_recs.append({
                    "global_m": gm,
                    "staff": st_use,
                    "mode": "level_c_whole_bar_sweep",
                    "path": str(fp),
                    "width_px": im_c.width,
                    "height_px": im_c.height,
                    "rendered_sp": eff_sp,
                    "has_rest_ref": bool(has_short_rest_in_bar and ti == 1),
                    "label": hdr,
                })
        else:
            for ti, sp_item in enumerate(suspects[:2], start=1):
                st_use = int(sp_item.get("staff") or 1)
                if st_use not in st_info:
                    st_use = next(iter(st_info.keys()))
                sy0, sy1, sp_s = st_info[st_use]
                top_lim, bot_lim = _corridor_limits(st_use)
                ref_k = "rest" if sp_item.get("attach_rest_ref") else None
                hdr = f"M{gm} {sp_item['label']} (精准定位 C 档)"
                im_c, eff_sp = crop_level_c_staff(
                    src_im,
                    sp_item["x0"],
                    sp_item["x1"],
                    sy0,
                    sy1,
                    sp_s,
                    corridor_top_limit=top_lim,
                    corridor_bot_limit=bot_lim,
                    ref_kind=ref_k,
                    header_text=hdr,
                )
                fp = out_dir / f"{unit_key}_m{gm:03d}_c_focus_a{attempt_num}_{ti}.jpg"
                im_c.save(fp, format="JPEG", quality=93, subsampling=0, optimize=True)
                out_recs.append({
                    "global_m": gm,
                    "staff": st_use,
                    "mode": "level_c_targeted",
                    "path": str(fp),
                    "width_px": im_c.width,
                    "height_px": im_c.height,
                    "rendered_sp": eff_sp,
                    "has_rest_ref": bool(ref_k == "rest"),
                    "label": hdr,
                })

    return out_recs


def render_overbeat_level_c_crop(
    clean_path: Path | str,
    measure_boxes: list[tuple[float, float]] | list[list[float]],
    clean_x0_page: float,
    clean_y0_page: float,
    global_m_start: int,
    staves_matched: list[dict[str, Any]],
    anchors_for_gm: list[dict[str, Any]],
    out_dir: Path,
    *,
    unit_key: str,
    gm: int,
    staff: int,
    over_q: float,
    has_rests: bool = False,
) -> dict[str, Any] | None:
    """Pre-attach 1 crisp Level C (sp ~= 38px) crop for an over-beat skeleton window
    (e.g. M15 +1.25q repeated 16th-rest/32nd figure or M18 +0.375q tail rapide grace run).
    Picks the densest quarter of the bar (ties favor Beat 1 [0.0..0.34]); attaches the
    bundled top `rest_ref_strip` whenever the over-beat staff contains rest events."""
    src_p = Path(clean_path)
    if not src_p.is_file() or not staves_matched:
        return None
    mi = int(gm) - int(global_m_start)
    if mi < 0 or mi >= len(measure_boxes):
        return None

    out_dir.mkdir(parents=True, exist_ok=True)
    src_im = Image.open(src_p).convert("RGB")
    W, H = src_im.size
    bx0 = max(0.0, float(measure_boxes[mi][0]) - float(clean_x0_page))
    bx1 = min(float(W), float(measure_boxes[mi][1]) - float(clean_x0_page))
    bw = bx1 - bx0
    if bw <= 12.0:
        return None

    st_info: dict[int, tuple[float, float, float]] = {}
    for idx, st in enumerate(staves_matched, start=1):
        sn = int(st.get("staff") or idx)
        sp_s = float(st.get("sp") or 10.0)
        sy0 = float(st.get("y0_clean") if st.get("y0_clean") is not None else (float(st.get("y0") or 0.0) - clean_y0_page))
        sy1 = float(st.get("y1_clean") if st.get("y1_clean") is not None else (float(st.get("y1") or (sy0 + 4 * sp_s)) - clean_y0_page))
        st_info[sn] = (sy0, sy1, max(6.0, sp_s))

    st_use = int(staff) if int(staff) in st_info else next(iter(st_info.keys()))
    sy0, sy1, sp_s = st_info[st_use]
    top_lim = 0
    bot_lim = H
    if st_use == 1 and 2 in st_info:
        bot_lim = min(H, int(round(0.5 * (sy1 + st_info[2][0]) + 1.2 * sp_s)))
    elif st_use == 2 and 1 in st_info:
        top_lim = max(0, int(round(0.5 * (st_info[1][1] + sy0) - 1.2 * sp_s)))

    # Pick the densest quarter of the bar (Beat 1 wins ties for uniform repeated patterns like M15;
    # tail grace runs like M18 rapide naturally peak in the last quarter [0.66..1.0]).
    quarters = [(0.00, 0.34, "前半首拍"), (0.24, 0.56, "中前拍"), (0.46, 0.78, "中后拍"), (0.66, 1.00, "尾拍")]
    xs_st = [
        float(a.get("cx_clean"))
        for a in (anchors_for_gm or [])
        if isinstance(a, dict)
        and a.get("cx_clean") is not None
        and int(a.get("staff") or 1) == st_use
        and not a.get("chord")
    ]
    best_q = quarters[0]
    best_cnt = -1
    for q_f0, q_f1, q_lbl in quarters:
        qx0 = bx0 + q_f0 * bw
        qx1 = bx0 + q_f1 * bw
        cnt = sum(1 for x in xs_st if qx0 <= x <= qx1)
        if cnt > best_cnt:
            best_cnt = cnt
            best_q = (q_f0, q_f1, q_lbl)

    cx0 = max(0.0, bx0 + best_q[0] * bw - 1.2 * sp_s)
    cx1 = min(float(W), bx0 + best_q[1] * bw + 1.2 * sp_s)
    ref_k = "rest" if has_rests else None
    hdr = f"M{gm} S{st_use} 超拍(+{over_q:.2f}q) {best_q[2]} C 档预检 — 核对符杠/休止符钩数/小倚音"
    im_c, eff_sp = crop_level_c_staff(
        src_im,
        cx0,
        cx1,
        sy0,
        sy1,
        sp_s,
        corridor_top_limit=top_lim,
        corridor_bot_limit=bot_lim,
        ref_kind=ref_k,
        header_text=hdr,
    )
    fp = out_dir / f"{unit_key}_m{gm:03d}_s{st_use}_overbeat_c.jpg"
    im_c.save(fp, format="JPEG", quality=93, subsampling=0, optimize=True)
    return {
        "global_m": int(gm),
        "staves": [st_use],
        "mode": "overbeat_level_c",
        "path": str(fp),
        "width_px": im_c.width,
        "height_px": im_c.height,
        "rendered_sp": eff_sp,
        "has_rest_ref": bool(ref_k == "rest"),
        "label": hdr,
    }


def render_r2_outer_ruler_on_crop(
    crop_im: Image.Image,
    rh_ticks: list[tuple[float, int]],
    lh_ticks: list[tuple[float, int]],
    *,
    cx0: float = 0.0,
    scale: float = 1.0,
) -> Image.Image:
    """Wrap a rendered spanner crop with non-occluding outer-margin R2 note-index rulers:
    - Top blue bar: `RH#` 1..N (staggered 2 rows when dense dx < 24px)
    - Bottom green bar: `LH#` 1..M
    - Subtle hairline vertical guide lines (`1px`) down/up to outer edge of staves without
      clobbering any slurs, beams, or noteheads.
    """
    if not rh_ticks and not lh_ticks:
        return crop_im

    cw, ch = crop_im.size
    top_h = 34 if rh_ticks else 0
    bot_h = 30 if lh_ticks else 0
    out = Image.new("RGB", (cw, top_h + ch + bot_h), (255, 255, 255))
    out.paste(crop_im, (0, top_h))
    dr = ImageDraw.Draw(out)
    f_num = _load_ui_font(12, bold=True)
    f_tag = _load_ui_font(11, bold=True)

    if top_h > 0:
        dr.rectangle([0, 0, cw - 1, top_h - 1], fill=(239, 246, 255))
        dr.line([0, top_h - 1, cw - 1, top_h - 1], fill=(147, 197, 253), width=1)
        dr.text((4, 8), "RH#", fill=(30, 64, 175), font=f_tag)
        rh_pts = sorted(
            [(int(round((float(x) - float(cx0)) * float(scale))), int(idx)) for x, idx in rh_ticks],
            key=lambda p: p[0],
        )
        # Filter to in-bounds
        rh_pts = [(px, idx) for px, idx in rh_pts if 26 <= px <= cw - 4]
        dense = any((rh_pts[k + 1][0] - rh_pts[k][0]) < 24 for k in range(len(rh_pts) - 1))
        for k, (px, idx) in enumerate(rh_pts):
            # Subtle hairline guide into upper margin (top 22% of crop, faint tint so ink stays readable)
            dr.line([px, top_h - 5, px, top_h + min(42, ch // 5)], fill=(191, 219, 254), width=1)
            dr.line([px, top_h - 6, px, top_h - 1], fill=(37, 99, 235), width=1)
            lbl = str(idx)
            bb = dr.textbbox((0, 0), lbl, font=f_num)
            lw = bb[2] - bb[0]
            ly = (3 if (k % 2 == 0) else 16) if dense else 9
            dr.text((max(26, min(cw - lw - 2, px - lw // 2)), ly), lbl, fill=(30, 58, 138), font=f_num)

    if bot_h > 0:
        by0 = top_h + ch
        dr.rectangle([0, by0, cw - 1, by0 + bot_h - 1], fill=(236, 253, 245))
        dr.line([0, by0, cw - 1, by0], fill=(110, 231, 183), width=1)
        dr.text((4, by0 + 8), "LH#", fill=(6, 95, 70), font=f_tag)
        lh_pts = sorted(
            [(int(round((float(x) - float(cx0)) * float(scale))), int(idx)) for x, idx in lh_ticks],
            key=lambda p: p[0],
        )
        lh_pts = [(px, idx) for px, idx in lh_pts if 26 <= px <= cw - 4]
        dense_l = any((lh_pts[k + 1][0] - lh_pts[k][0]) < 24 for k in range(len(lh_pts) - 1))
        for k, (px, idx) in enumerate(lh_pts):
            dr.line([px, max(top_h, by0 - min(42, ch // 5)), px, by0 + 4], fill=(167, 243, 208), width=1)
            dr.line([px, by0, px, by0 + 5], fill=(5, 150, 105), width=1)
            lbl = str(idx)
            bb = dr.textbbox((0, 0), lbl, font=f_num)
            lw = bb[2] - bb[0]
            ly = (by0 + 3 if (k % 2 == 0) else by0 + 15) if dense_l else (by0 + 8)
            dr.text((max(26, min(cw - lw - 2, px - lw // 2)), ly), lbl, fill=(6, 78, 59), font=f_num)

    return out


def render_level_d_corridor_sheets(
    corridor_items: list[dict[str, Any]],
    out_dir: Path,
    *,
    sheet_width: int = 1080,
    max_strips_per_sheet: int = 4,
) -> list[dict[str, Any]]:
    """Stack calibrated Level D pure-corridor strips (top `8----┐` 8va dashed lines and
    bottom/between `< >` hairpins) vertically at full width (~1060px) with zero
    destructive downscaling."""
    if not corridor_items:
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    for old_p in out_dir.glob("corridor_d_*.jpg"):
        try:
            old_p.unlink()
        except Exception:
            pass

    f_hdr = _load_ui_font(15, bold=True)
    f_banner = _load_ui_font(16, bold=True)
    img_cache: dict[str, Image.Image] = {}

    def _get_src(ps: str) -> Image.Image | None:
        if ps in img_cache:
            return img_cache[ps]
        if not ps or not os.path.isfile(ps):
            return None
        try:
            im = Image.open(ps).convert("RGB")
            img_cache[ps] = im
            return im
        except Exception:
            return None

    pad = 10
    banner_h = 30
    strip_hdr_h = 24
    strip_max_w = sheet_width - 2 * pad
    strip_max_h = 152

    out_sheets: list[dict[str, Any]] = []
    for si in range(0, len(corridor_items), max(1, int(max_strips_per_sheet))):
        chunk = corridor_items[si : si + max_strips_per_sheet]
        rendered: list[tuple[str, str, Image.Image]] = []
        ids_in: list[str] = []
        for it in chunk:
            src = _get_src(str(it.get("image_path") or ""))
            if src is None:
                continue
            sw, sh = src.size
            bx = it.get("crop_box") or (0, 0, sw, sh)
            x0 = max(0, min(sw - 4, int(round(float(bx[0])))))
            y0 = max(0, min(sh - 4, int(round(float(bx[1])))))
            x1 = max(x0 + 4, min(sw, int(round(float(bx[2])))))
            y1 = max(y0 + 4, min(sh, int(round(float(bx[3])))))
            crop = src.crop((x0, y0, x1, y1))
            sc = min(2.4, float(strip_max_w) / max(1.0, float(crop.width)), float(strip_max_h) / max(1.0, float(crop.height)))
            nw = max(16, int(round(crop.width * sc)))
            nh = max(16, int(round(crop.height * sc)))
            z = crop.resize((nw, nh), Image.Resampling.LANCZOS)
            z = ImageEnhance.Contrast(z).enhance(1.20)
            rendered.append((str(it.get("kind") or "hairpin"), str(it.get("label") or it.get("id") or ""), z))
            ids_in.append(str(it.get("id") or ""))

        if not rendered:
            continue
        tot_h = banner_h + pad + sum(strip_hdr_h + r[2].height + pad for r in rendered)
        canvas = Image.new("RGB", (sheet_width, tot_h), (245, 247, 250))
        dr = ImageDraw.Draw(canvas)
        dr.rectangle([0, 0, sheet_width - 1, banner_h - 1], fill=(20, 30, 48))
        sh_idx = len(out_sheets) + 1
        dr.text(
            (10, 5),
            f"Level D 走廊专检条 #{sh_idx}（仅用于核对 8va 虚线折钩与发夹线 < > 方向）",
            fill=(255, 255, 255),
            font=f_banner,
        )
        cy = banner_h + pad
        for kind, lbl, z in rendered:
            bg = (15, 118, 110) if kind == "hairpin" else (21, 128, 61)
            dr.rectangle([pad, cy, sheet_width - pad - 1, cy + strip_hdr_h - 1], fill=bg)
            dr.text((pad + 8, cy + 3), lbl[:88], fill=(255, 255, 255), font=f_hdr)
            cy += strip_hdr_h
            dr.rectangle([pad, cy, sheet_width - pad - 1, cy + z.height + 1], fill=(255, 255, 255), outline=(148, 163, 184))
            ox = pad + (strip_max_w - z.width) // 2
            canvas.paste(z, (ox, cy + 1))
            cy += z.height + pad

        out_p = out_dir / f"corridor_d_{sh_idx:02d}.jpg"
        canvas.save(out_p, format="JPEG", quality=93, subsampling=0, optimize=True)
        out_sheets.append({
            "sheet_index": sh_idx,
            "path": str(out_p),
            "width_px": canvas.width,
            "height_px": canvas.height,
            "ids": ids_in,
        })
    return out_sheets


def scan_articulation_ink_sentinel(
    clean_rgb: np.ndarray,
    staff_y0: float,
    staff_y1: float,
    sp: float,
    bar_x0: float,
    bar_x1: float,
    note_xs: list[float],
) -> float | None:
    """Fast deterministic 2D sentinel on high-res clean.png: scans just above and below
    staff/noteheads for >=2 isolated small dark ink blobs (staccato dots or staccatissimo
    wedges that are invisible at Level A). Returns a representative beat center x if found."""
    try:
        import cv2
    except Exception:
        return None
    if clean_rgb.ndim != 3 or len(note_xs) < 2:
        return None
    H, W = clean_rgb.shape[:2]
    sp_f = max(6.0, float(sp))
    ix0 = max(0, int(round(bar_x0)))
    ix1 = min(W, int(round(bar_x1)))
    if ix1 <= ix0 + int(3 * sp_f):
        return None

    gray = np.dot(clean_rgb[..., :3].astype(np.float32), np.array([0.299, 0.587, 0.114], dtype=np.float32)).astype(np.uint8)
    dark = (gray < 165).astype(np.uint8)

    # Scan two narrow bands just outside the 5-line staff where staccato/staccatissimo dots live
    bands = [
        (max(0, int(round(staff_y0 - 3.6 * sp_f))), max(0, int(round(staff_y0 - 0.35 * sp_f)))),
        (min(H, int(round(staff_y1 + 0.35 * sp_f))), min(H, int(round(staff_y1 + 3.6 * sp_f)))),
    ]
    hit_xs: list[float] = []
    min_dim = max(2, int(round(0.18 * sp_f)))
    max_w = max(6, int(round(0.95 * sp_f)))
    max_h = max(7, int(round(1.35 * sp_f)))
    min_area = max(4, int(round(0.05 * sp_f * sp_f)))
    max_area = max(30, int(round(0.90 * sp_f * sp_f)))

    for ya, yb in bands:
        if yb - ya < max(6, int(round(0.6 * sp_f))):
            continue
        roi = dark[ya:yb, ix0:ix1]
        n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(roi, connectivity=8)
        for li in range(1, n_lbl):
            x, y, w, h, area = stats[li]
            if not (min_dim <= w <= max_w and min_dim <= h <= max_h and min_area <= area <= max_area):
                continue
            # Must sit horizontally close to a detected notehead x (within 0.65*sp)
            cx = float(ix0 + x + 0.5 * w)
            if any(abs(cx - nx) <= 0.65 * sp_f for nx in note_xs):
                hit_xs.append(cx)

    if len(hit_xs) >= 2:
        hit_xs.sort()
        # Return representative x around the first cluster of 2-3 dots
        return float(hit_xs[min(1, len(hit_xs) - 1)])
    return None
