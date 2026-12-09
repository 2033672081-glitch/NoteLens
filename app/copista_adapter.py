"""Copista-28m / 2m inference adapter with selectable testbench switches and disk-cache reuse."""

from __future__ import annotations

import os
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from PIL import Image

from app.musicxml_merger import merge_musicxml_pages
from app.percussion_decoder import append_percussion_parts_to_xml
from app.score_text_ocr import extract_page_texts


COPISTERIA_SRC = Path(__file__).resolve().parent.parent / "vendor" / "copisteria" / "src"
if str(COPISTERIA_SRC) not in sys.path:
    sys.path.insert(0, str(COPISTERIA_SRC))


_EVIDENCE_MODEL: Any = None
_STAFF_DEDUP_INSTALLED: bool = False
_ENABLE_STAFF_DEDUP: bool = True
_ASSIGN_GUARD_INSTALLED: bool = False
_SYSTEMS_RESCUE_INSTALLED: bool = False
_CHORD_MERGE_GUARD_INSTALLED: bool = False
_ACTIVE_SPLIT_LINES: list[tuple[float, float, float]] = []
_ACTIVE_MEASURE_BOXES: list[tuple[float, float]] = []
_SPLIT_NOTES_ONLY: bool = True
_ACTIVE_PERC_EXCLUDE_Y: list[tuple[float, float]] = []


def _dedupe_overlapping_staves(staves: list[Any], syms: list[Any]) -> list[Any]:
    """Drop duplicate detections of the same physical staff without affecting multi-part staves."""
    if len(staves) <= 1:
        return staves
    notes = [s for s in syms if s.fam in ("note", "rest") and s.p >= 0.5]
    sps = sorted(st.sp for st in staves)
    med_sp = sps[len(sps) // 2]

    def _score(st: Any) -> tuple[int, int, float, float]:
        n_notes = sum(
            1 for n in notes
            if st.y0 - st.sp <= n.cy <= st.y1 + st.sp and st.x0 <= n.cx <= st.x1
        )
        return (len(st.bars), n_notes, st.x1 - st.x0, -abs(st.sp - med_sp))

    kept: list[Any] = []
    for st in sorted(staves, key=_score, reverse=True):
        h = max(1.0, st.y1 - st.y0)
        dup = None
        for prev in kept:
            y_ov = min(st.y1, prev.y1) - max(st.y0, prev.y0)
            if y_ov <= 0:
                continue
            yr = y_ov / min(h, max(1.0, prev.y1 - prev.y0))
            if yr >= 0.5 and abs(st.mid - prev.mid) <= 2.5 * min(st.sp, prev.sp):
                dup = prev
                break
        if dup is not None:
            dup.x0 = min(dup.x0, st.x0)
            dup.x1 = max(dup.x1, st.x1)
            dup.bars = sorted(set(dup.bars) | set(st.bars), key=lambda i: syms[i].cx)
            continue
        kept.append(st)
    kept.sort(key=lambda st: st.mid)
    return kept


def _merge_overfull_chord_events(events: list[Any], sp: float, bar_len: Any) -> None:
    """In overfull bars, merge adjacent same-voice/same-dur/compatible-stem notes within 1.35*sp into chords."""
    if bar_len is None or not events or sp <= 0:
        return
    by_voice: dict[int, list[Any]] = {}
    for e in sorted(events, key=lambda ev: ev.x):
        by_voice.setdefault(e.voice, []).append(e)

    for evs in by_voice.values():
        total_dur = sum(
            e.dur for e in evs
            if e.kind in ("note", "rest") and e.grace == "none" and not e.chord
        )
        if total_dur <= bar_len:
            continue
        root = None
        for e in evs:
            if e.kind != "note" or e.grace != "none":
                root = None
                continue
            if e.chord:
                continue
            if (
                root is not None
                and total_dur > bar_len
                and e.dur == root.dur
                and abs(e.x - root.x) <= 1.35 * sp
                and not (root.stem and e.stem and root.stem != e.stem)
            ):
                e.chord = True
                total_dur -= e.dur
            else:
                root = e


def _install_chord_merge_guard() -> None:
    """Wrap copisteria.write._voices once to merge split chords in overfull bars."""
    global _CHORD_MERGE_GUARD_INSTALLED
    if _CHORD_MERGE_GUARD_INSTALLED:
        return
    from copisteria import write

    orig_voices = write._voices

    def _wrapped_voices(events, sp, single_staff_part=True, bar_len=None, score=None):
        _merge_overfull_chord_events(events, sp, bar_len)
        return orig_voices(
            events, sp,
            single_staff_part=single_staff_part,
            bar_len=bar_len,
            score=score,
        )

    write._voices = _wrapped_voices
    _CHORD_MERGE_GUARD_INSTALLED = True


def _install_staff_dedup() -> None:
    """Wrap copisteria.front._ink_staves_from once to remove 2D-overlapping duplicate staves."""
    global _STAFF_DEDUP_INSTALLED
    if _STAFF_DEDUP_INSTALLED:
        return
    from copisteria import front

    orig = front._ink_staves_from

    def _wrapped(page, gray, syms):
        staves = orig(page, gray, syms)
        if not staves:
            return staves
        if _ENABLE_STAFF_DEDUP:
            staves = _dedupe_overlapping_staves(staves, syms)
        if _ACTIVE_PERC_EXCLUDE_Y:
            staves = [
                st for st in staves
                if not any(py0 <= st.mid <= py1 for py0, py1 in _ACTIVE_PERC_EXCLUDE_Y)
            ]
        return staves

    front._ink_staves_from = _wrapped
    _STAFF_DEDUP_INSTALLED = True


def _install_assign_guard() -> None:
    """Wrap copisteria.front._assign once to enforce per-page horizontal split barriers."""
    global _ASSIGN_GUARD_INSTALLED
    if _ASSIGN_GUARD_INSTALLED:
        return
    import math
    from copisteria import front

    orig_assign = front._assign

    def _guarded_assign(syms, staves, only=None):
        lines = _ACTIVE_SPLIT_LINES
        perc_ex = _ACTIVE_PERC_EXCLUDE_Y
        if not lines and not perc_ex:
            return orig_assign(syms, staves, only=only)
        if not staves:
            return orig_assign(syms, staves, only=only)

        # Keep only valid lines that sit between staves (not inside any 5-line band) and have staves on both sides
        valid_lines: list[tuple[float, float, float]] = []
        for x0, x1, ly in lines:
            if any(st.y0 <= ly <= st.y1 for st in staves):
                continue
            has_above = any(st.mid < ly for st in staves)
            has_below = any(st.mid >= ly for st in staves)
            if has_above and has_below:
                valid_lines.append((min(x0, x1), max(x0, x1), ly))

        if not valid_lines and not perc_ex:
            return orig_assign(syms, staves, only=only)

        left = min((st.x0 for st in staves), default=0.0)
        right = max((st.x1 for st in staves), default=0.0)
        for k, st in enumerate(staves):
            for j, i in enumerate(st.bars):
                syms[i].staff, syms[i].bar = k, j

        for s in (syms if only is None else only):
            if s.staff >= 0 or s.fam == "measure":
                continue
            if perc_ex and any(py0 <= s.cy <= py1 for py0, py1 in perc_ex):
                continue
            x = s.box[2] if s.cls == "barLine_repeat_start" else s.cx
            covering = [ly for lx0, lx1, ly in valid_lines if lx0 <= x <= lx1]
            if _SPLIT_NOTES_ONLY and s.fam not in ("note", "rest"):
                covering = []
            best, bc, bbar = -1, math.inf, -1
            pos = None
            if s.fam in ("note", "rest") and s.attrs.get("staff_position") not in (None, "<na>"):
                try:
                    pos = int(s.attrs["staff_position"])
                except ValueError:
                    pos = None
                if pos is not None and (abs(pos) >= 20 or float(s.attr_p.get("staff_position", 1.0)) < 0.5):
                    pos = None
            for k, st in enumerate(staves):
                if not (left - 4 * st.sp <= x <= right + 4 * st.sp):
                    continue
                if any((s.cy < ly and st.mid >= ly) or (s.cy >= ly and st.mid < ly) for ly in covering):
                    continue
                j, y0, y1, sp = front._band(syms, st, x)
                d = max(0.0, y0 - s.cy, s.cy - y1) / sp
                if pos is not None and s.fam == "note":
                    implied = ((y0 + y1) / 2 - s.cy) / (sp / 2)
                    d = min(d + 1.0, abs(implied - pos) / 2) if d > 0 else abs(implied - pos) / 2
                if d < bc:
                    best, bc, bbar = k, d, j
            if best >= 0 and bc <= front.ASSIGN_MAX_SP:
                s.staff, s.bar = best, bbar

    front._assign = _guarded_assign
    _ASSIGN_GUARD_INSTALLED = True


def _install_systems_staff_rescue() -> None:
    """Wrap copisteria.front._systems once to rescue missed 5-line staves between consecutive user split lines."""
    global _SYSTEMS_RESCUE_INSTALLED
    if _SYSTEMS_RESCUE_INSTALLED:
        return
    import numpy as np
    from copisteria import front

    orig_systems = front._systems

    def _wrapped_systems(syms, staves, mask, ink=False, levels=None):
        if _ENABLE_STAFF_DEDUP and staves and not ink:
            deduped = _dedupe_overlapping_staves(staves, syms)
            if len(deduped) != len(staves):
                staves[:] = deduped
        lines = _ACTIVE_SPLIT_LINES
        if lines and len(lines) >= 2 and levels is not None and staves:
            lines_s = sorted(lines, key=lambda ln: ln[2])
            sps = sorted(st.sp for st in staves)
            ref_sp = sps[len(sps) // 2] if sps else 12.0
            ref_x0 = min(st.x0 for st in staves)
            ref_x1 = max(st.x1 for st in staves)
            h, w = levels.shape[:2]
            added = False

            for (ax0, ax1, ay), (bx0, bx1, by) in zip(lines_s, lines_s[1:]):
                if by - ay < 2.8 * ref_sp or by - ay > 16.0 * ref_sp:
                    continue
                if any(ay <= st.mid <= by for st in staves):
                    continue
                mid_y = 0.5 * (ay + by)
                if _ACTIVE_PERC_EXCLUDE_Y and any(py0 <= mid_y <= py1 for py0, py1 in _ACTIVE_PERC_EXCLUDE_Y):
                    continue
                ya, yb = max(0, int(ay) + 2), min(h - 1, int(by) - 2)
                xa = max(0, int(max(ax0, bx0, ref_x0)))
                xb = min(w, int(min(ax1, bx1, ref_x1)))
                if xb - xa < 50 or yb - ya < 3 * ref_sp:
                    continue

                band = levels[ya : yb + 1, xa:xb]
                dark = (band < 200).mean(axis=1)
                best = (0.0, 0.0, ref_sp)
                for sp in np.arange(0.75 * ref_sp, 1.35 * ref_sp, 0.5):
                    span = int(round(4 * sp))
                    if span >= len(dark) - 1:
                        continue
                    for y0 in range(0, len(dark) - span):
                        vals = [dark[min(len(dark) - 1, int(round(y0 + k * sp)))] for k in range(5)]
                        if min(vals) >= 0.15:
                            sc = sum(vals) / 5.0
                            if sc > best[0]:
                                best = (sc, float(ya + y0), float(sp))
                if best[0] >= 0.30:
                    y0_found, sp_found = best[1], best[2]
                    staves.append(
                        front.Staff(
                            bars=[],
                            sp=sp_found,
                            y0=y0_found,
                            y1=y0_found + 4.0 * sp_found,
                            x0=float(ref_x0),
                            x1=float(ref_x1),
                        )
                    )
                    added = True
            if added:
                staves.sort(key=lambda st: st.mid)

        # Clamp single-staff x0 outliers (e.g. handwritten margin circle or partial percussion line)
        med_x0 = 0.0
        if len(staves) >= 3:
            sps_now = sorted(st.sp for st in staves)
            ref_sp_now = sps_now[len(sps_now) // 2] if sps_now else 12.0
            x0s_now = sorted(st.x0 for st in staves)
            med_x0 = x0s_now[len(x0s_now) // 2]
            for st in staves:
                if st.x0 < med_x0 - 3.0 * ref_sp_now or st.x0 > med_x0 + 8.0 * ref_sp_now:
                    st.x0 = med_x0

        systems = orig_systems(syms, staves, mask, ink=ink, levels=levels)
        if len(systems) > 1 and staves:
            systems = _merge_split_same_page_systems(front, syms, staves, systems, mask, levels, ink=ink)
        if systems and staves:
            systems = _split_merged_double_systems(front, syms, staves, systems, mask, levels, ink=ink)
        if _ACTIVE_MEASURE_BOXES and staves:
            mboxes = _ACTIVE_MEASURE_BOXES
            for st in staves:
                old_bars = list(st.bars)
                used_old: set[int] = set()
                new_bars: list[int] = []
                for mx0, mx1 in mboxes:
                    best_bi = -1
                    best_ov = 0.25 * max(1.0, mx1 - mx0)
                    for bi in old_bars:
                        if bi in used_old or not (0 <= bi < len(syms)):
                            continue
                        bx0, _, bx1, _ = syms[bi].box
                        ov = min(bx1, mx1) - max(bx0, mx0)
                        if ov > best_ov:
                            best_ov = ov
                            best_bi = bi
                    if best_bi >= 0:
                        used_old.add(best_bi)
                        b = syms[best_bi].box
                        syms[best_bi].box = (mx0, b[1], mx1, b[3])
                        new_bars.append(best_bi)
                    else:
                        new_idx = len(syms)
                        syms.append(
                            front.Sym(
                                i=new_idx,
                                cls="measure",
                                post={},
                                p=1.0,
                                n=1,
                                box=(mx0, st.y0 - 2.0 * st.sp, mx1, st.y1 + 2.0 * st.sp),
                                synthetic=True,
                            )
                        )
                        new_bars.append(new_idx)
                st.bars = new_bars
                st.x0 = min(st.x0, mboxes[0][0])
                st.x1 = max(st.x1, mboxes[-1][1])
            for sy_obj in systems:
                sy_obj.columns = [list(range(len(mboxes))) for _ in sy_obj.staves]
        return systems

    front._systems = _wrapped_systems
    _SYSTEMS_RESCUE_INSTALLED = True


def _has_local_left_connector(a: Any, b: Any, levels: Any, mask: Any, ref_sp: float) -> bool:
    """Check if a vertical/slightly-slanted system barline connects staff `a` to staff `b` across their gap."""
    import numpy as np

    y0 = max(0, int(a.y1) - 1)
    y1 = int(b.y0) + 1
    if y1 <= y0 + 2:
        return True
    x_min = max(0, int(min(a.x0, b.x0) - 2.0 * ref_sp))
    x_max = int(max(a.x0, b.x0) + 5.0 * ref_sp)
    if x_max <= x_min + 4:
        return False

    if levels is not None:
        h, w = levels.shape[:2]
        y1 = min(h, y1)
        x_max = min(w, x_max)
        if y1 <= y0 + 2 or x_max <= x_min + 4:
            return False
        patch = levels[y0:y1, x_min:x_max] < 185
    elif mask is not None:
        h, w = mask.shape[:2]
        y1 = min(h, y1)
        x_max = min(w, x_max)
        if y1 <= y0 + 2 or x_max <= x_min + 4:
            return False
        patch = mask[y0:y1, x_min:x_max] > 0
    else:
        return False

    # Sliding 10px-wide vertical corridor tolerates paper curvature / slight slant without needing barline alignment
    strip_w = min(10, patch.shape[1])
    best_cov = 0.0
    for cx in range(0, patch.shape[1] - strip_w + 1):
        cov = float(patch[:, cx : cx + strip_w].any(axis=1).mean())
        if cov > best_cov:
            best_cov = cov
    return best_cov >= 0.72


def _system_clef_signature(syms: list[Any], staves: list[Any], sy: Any) -> list[str]:
    sig: list[str] = []
    for k in sy.staves:
        st = staves[k]
        best_c = "G"
        best_x = 1e9
        for s in syms:
            if s.fam == "clef" and st.y0 - st.sp <= s.cy <= st.y1 + st.sp and s.cx < best_x:
                best_x = s.cx
                cls_s = str(s.cls)
                if "F" in cls_s:
                    best_c = "F"
                elif "C3" in cls_s:
                    best_c = "C3"
                elif "C4" in cls_s:
                    best_c = "C4"
                else:
                    best_c = "G"
        sig.append(best_c)
    return sig


def _merge_split_same_page_systems(
    front: Any,
    syms: list[Any],
    staves: list[Any],
    systems: list[Any],
    mask: Any,
    levels: Any,
    ink: bool = False,
) -> list[Any]:
    """Merge adjacent Systems that belong to one orchestral system split by a 1-line percussion staff or gap."""
    sps = sorted(st.sp for st in staves)
    ref_sp = sps[len(sps) // 2] if sps else 12.0

    merged: list[Any] = [systems[0]]
    for sy_next in systems[1:]:
        sy_prev = merged[-1]
        a = staves[sy_prev.staves[-1]]
        b = staves[sy_next.staves[0]]
        gap = b.y0 - a.y1

        # Never merge if there is a huge vertical page-break gap without a connector
        has_conn = _has_local_left_connector(a, b, levels, mask, ref_sp)
        is_perc_bridge = len(sy_prev.staves) == 1 or len(sy_next.staves) == 1

        # Guard against merging two genuinely separate systems of the same instruments
        sig_a = _system_clef_signature(syms, staves, sy_prev)
        sig_b = _system_clef_signature(syms, staves, sy_next)
        same_instrument_repeat = (
            len(sig_a) >= 3
            and len(sig_a) == len(sig_b)
            and sig_a == sig_b
        )

        should_merge = False
        if has_conn and not same_instrument_repeat:
            should_merge = True
        elif is_perc_bridge and gap <= 7.0 * ref_sp and has_conn:
            should_merge = True

        if should_merge:
            sy_prev.staves.extend(sy_next.staves)
        else:
            merged.append(sy_next)

    if len(merged) == len(systems):
        return systems

    # Re-index staves and recompute bar columns on merged systems
    for n, sy in enumerate(merged):
        for pos, k in enumerate(sy.staves):
            staves[k].system, staves[k].pos = n, pos
        ref = max(
            sy.staves,
            key=lambda k: (
                sum(not syms[i].synthetic for i in staves[k].bars),
                -sum(syms[i].synthetic for i in staves[k].bars),
            ),
        )
        if ink:
            front._segment(syms, staves, sy, mask)
        elif mask is not None and len(sy.staves) > 1:
            front._joint_bars(syms, staves, sy, mask)
        else:
            front._reconcile(syms, staves, sy, ref)
        rb = [syms[i].box for i in staves[ref].bars]
        cols = []
        for k in sy.staves:
            row = []
            for i in staves[k].bars:
                b = syms[i].box
                ov = [min(b[2], r[2]) - max(b[0], r[0]) for r in rb]
                row.append(max(range(len(rb)), key=lambda j: ov[j]))
            cols.append(row)
        sy.columns = cols
    return merged


def _split_merged_double_systems(
    front: Any,
    syms: list[Any],
    staves: list[Any],
    systems: list[Any],
    mask: Any,
    levels: Any,
    ink: bool = False,
) -> list[Any]:
    """Split a giant System (>= 18 staves) back into two systems at its widest mid-gap when left connector is absent."""
    sps = sorted(st.sp for st in staves)
    ref_sp = sps[len(sps) // 2] if sps else 12.0
    out_systems: list[Any] = []
    changed = False

    for sy in systems:
        n = len(sy.staves)
        if n < 18:
            out_systems.append(sy)
            continue
        lo = max(1, int(n * 0.35))
        hi = min(n - 1, int(n * 0.65) + 1)
        if hi <= lo:
            out_systems.append(sy)
            continue
        all_gaps = sorted(staves[sy.staves[i + 1]].y0 - staves[sy.staves[i]].y1 for i in range(n - 1))
        med_gap = all_gaps[len(all_gaps) // 2] if all_gaps else 4.0 * ref_sp
        best_i = max(range(lo, hi), key=lambda i: staves[sy.staves[i + 1]].y0 - staves[sy.staves[i]].y1)
        a = staves[sy.staves[best_i]]
        b = staves[sy.staves[best_i + 1]]
        max_gap = b.y0 - a.y1
        if max_gap >= max(1.45 * med_gap, 5.5 * ref_sp) and not _has_local_left_connector(a, b, levels, mask, ref_sp):
            out_systems.append(front.System(staves=list(sy.staves[: best_i + 1])))
            out_systems.append(front.System(staves=list(sy.staves[best_i + 1 :])))
            changed = True
        else:
            out_systems.append(sy)

    if not changed:
        return systems

    for n, sy in enumerate(out_systems):
        for pos, k in enumerate(sy.staves):
            staves[k].system, staves[k].pos = n, pos
        ref = max(
            sy.staves,
            key=lambda k: (
                sum(not syms[i].synthetic for i in staves[k].bars),
                -sum(syms[i].synthetic for i in staves[k].bars),
            ),
        )
        if ink:
            front._segment(syms, staves, sy, mask)
        elif mask is not None and len(sy.staves) > 1:
            front._joint_bars(syms, staves, sy, mask)
        else:
            front._reconcile(syms, staves, sy, ref)
        rb = [syms[i].box for i in staves[ref].bars]
        cols = []
        for k in sy.staves:
            row = []
            for i in staves[k].bars:
                b = syms[i].box
                ov = [min(b[2], r[2]) - max(b[0], r[0]) for r in rb]
                row.append(max(range(len(rb)), key=lambda j: ov[j]))
            cols.append(row)
        sy.columns = cols
    return out_systems


def suggest_split_lines_for_page(
    png_path: Path,
    merge_overlapping_staves: bool = True,
    percussion_boxes: list[dict[str, float]] | None = None,
) -> list[dict[str, float]]:
    """Detect staves and pick minimum-ink horizontal split lines (with 2-pass stem screening and percussion avoidance)."""
    import cv2
    import numpy as np
    from copisteria.front import clean_page
    from copisteria.vision.page.staves import find_staves

    im = Image.open(png_path).convert("L")
    gray = np.asarray(im)
    w, h = im.width, im.height
    if w <= 0 or h <= 0:
        return []

    found = list(find_staves(im).staves)
    if not found:
        cleaned = Image.fromarray(clean_page(gray))
        found = list(find_staves(cleaned).staves)
    if len(found) < 2:
        return []

    boxes = [
        {
            "y0": float(st.top),
            "y1": float(st.bottom),
            "x0": float(st.x0),
            "x1": float(st.x1),
            "mid": (float(st.top) + float(st.bottom)) / 2.0,
        }
        for st in found
    ]
    if merge_overlapping_staves:
        boxes.sort(key=lambda b: b["x1"] - b["x0"], reverse=True)
        kept: list[dict[str, float]] = []
        for b in boxes:
            bh = max(1.0, b["y1"] - b["y0"])
            dup = None
            for prev in kept:
                y_ov = min(b["y1"], prev["y1"]) - max(b["y0"], prev["y0"])
                if y_ov > 0 and y_ov / min(bh, max(1.0, prev["y1"] - prev["y0"])) >= 0.5:
                    dup = prev
                    break
            if dup is not None:
                dup["x0"] = min(dup["x0"], b["x0"])
                dup["x1"] = max(dup["x1"], b["x1"])
            else:
                kept.append(b)
        boxes = kept

    boxes.sort(key=lambda b: b["mid"])
    if not boxes:
        return []

    sps = sorted(max(6.0, (b["y1"] - b["y0"]) / 4.0) for b in boxes)
    med_sp = sps[len(sps) // 2]

    # Lightweight 5-line comb rescue for staves missed by find_staves in dense pages (e.g. heavy ff/beams)
    if len(boxes) >= 2:
        ref_x0 = float(np.median([b["x0"] for b in boxes]))
        ref_x1 = float(np.median([b["x1"] for b in boxes]))
        xa = max(0, int(ref_x0))
        xb = min(w, int(ref_x1))
        if xb - xa >= 60:
            gaps = sorted(max(0.0, boxes[i + 1]["y0"] - boxes[i]["y1"]) for i in range(len(boxes) - 1))
            med_gap = gaps[len(gaps) // 2] if gaps else 4.0 * med_sp
            gap_thresh = max(1.6 * med_gap, 5.5 * med_sp)
            # Scan candidate intervals (including top margin in case the very first staff was missed)
            intervals: list[tuple[int, int]] = []
            if boxes[0]["y0"] > 6.0 * med_sp:
                intervals.append((max(0, int(boxes[0]["y0"] - 14.0 * med_sp)), int(boxes[0]["y0"] - 1.5 * med_sp)))
            for i in range(len(boxes) - 1):
                g = boxes[i + 1]["y0"] - boxes[i]["y1"]
                if g >= gap_thresh:
                    intervals.append((int(boxes[i]["y1"] + 1.5 * med_sp), int(boxes[i + 1]["y0"] - 1.5 * med_sp)))
            if h - boxes[-1]["y1"] > 6.0 * med_sp:
                intervals.append((int(boxes[-1]["y1"] + 1.5 * med_sp), min(h - 1, int(boxes[-1]["y1"] + 14.0 * med_sp))))

            rescued = False
            for ya, yb in intervals:
                if yb - ya < int(3.5 * med_sp):
                    continue
                band = gray[ya : yb + 1, xa:xb]
                dark = (band < 200).mean(axis=1)
                best = (0.0, 0.0, med_sp)
                for sp in np.arange(max(6.0, 0.85 * med_sp), 1.15 * med_sp + 0.1, 0.5):
                    span = int(round(4 * sp))
                    if span >= len(dark) - 1:
                        continue
                    for y0 in range(0, len(dark) - span):
                        vals = [float(dark[min(len(dark) - 1, int(round(y0 + k * sp)))]) for k in range(5)]
                        if min(vals) >= 0.25:
                            sc = sum(vals) / 5.0
                            if sc > best[0]:
                                best = (sc, float(ya + y0), float(sp))
                if best[0] >= 0.35:
                    ry0, rsp = best[1], best[2]
                    ry1 = ry0 + 4.0 * rsp
                    boxes.append({
                        "y0": ry0,
                        "y1": ry1,
                        "x0": ref_x0,
                        "x1": ref_x1,
                        "mid": 0.5 * (ry0 + ry1),
                    })
                    rescued = True
            if rescued:
                boxes.sort(key=lambda b: b["mid"])

    if percussion_boxes:
        ref_x0 = float(np.median([b["x0"] for b in boxes]))
        ref_x1 = float(np.median([b["x1"] for b in boxes]))
        for pb in percussion_boxes:
            px0 = float(pb.get("x0", 0.0)) * w
            px1 = float(pb.get("x1", 1.0)) * w
            py0 = float(pb["y0"]) * h
            py1 = float(pb["y1"]) * h
            if py1 <= py0:
                continue
            # Require horizontal alignment with the page's staves
            if min(px1, ref_x1) - max(px0, ref_x0) < 0.4 * max(1.0, ref_x1 - ref_x0):
                continue
            boxes.append({
                "y0": py0,
                "y1": py1,
                "x0": px0,
                "x1": px1,
                "mid": 0.5 * (py0 + py1),
                "is_perc": True,
            })
        boxes.sort(key=lambda b: b["mid"])

    if len(boxes) < 2:
        return []
    dark_u8 = (gray < 175).astype(np.uint8)
    stem_h = max(10, int(round(1.4 * med_sp)))
    stems_img = cv2.morphologyEx(
        dark_u8,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, stem_h)),
    )

    lines: list[dict[str, float]] = []
    for a, b in zip(boxes, boxes[1:]):
        if a.get("is_perc") and b.get("is_perc") and (b["y0"] - a["y1"]) < 1.8 * med_sp:
            continue
        y_top = max(0, int(round(a["y1"])) + 2)
        y_bot = min(h - 1, int(round(b["y0"])) - 2)
        if y_bot <= y_top:
            continue
        xa = max(0, int(round(min(a["x0"], b["x0"]))))
        xb = min(w, int(round(max(a["x1"], b["x1"]))))
        if xb - xa < 10:
            continue

        band = gray[y_top : y_bot + 1, xa:xb].astype(np.float32)
        ink = (255.0 - band).mean(axis=1)
        ys = np.arange(y_top, y_bot + 1, dtype=np.float32)
        mid = 0.5 * (y_top + y_bot)
        half_span = max(1.0, 0.5 * (y_bot - y_top))

        # Exclude full-height barlines present across >=70% of the gap
        sb = stems_img[y_top : y_bot + 1, xa:xb]
        bar_cols = sb.mean(axis=0) >= 0.70
        sb_no_bar = sb.copy()
        sb_no_bar[:, bar_cols] = 0
        stem_hits = sb_no_bar.sum(axis=1).astype(np.float32)

        # Pass 1: Prefer clean white rows with stem-crossing penalty while breaking ties toward midpoint
        score = ink + 2.0 * ((ys - mid) / half_span) ** 2 + 1.5 * stem_hits
        best_idx = int(np.argmin(score))
        best_y = float(ys[best_idx])

        # Pass 2: Screen for double-valley gaps separated by a note/beam cluster with vertical stems
        span_w = xb - xa
        dark_cols = (band < 165).sum(axis=1)
        dense_thresh = max(28, int(0.018 * span_w))
        valley_thresh = max(12, int(0.006 * span_w))
        dense_mask = dark_cols >= dense_thresh
        if np.any(dense_mask) and (y_bot - y_top) >= int(2.5 * med_sp):
            d_idxs = np.flatnonzero(dense_mask)
            # Group contiguous dense rows (gap <= 3 rows) and pick the tallest/strongest cluster
            clusters: list[tuple[int, int]] = []
            cs = ce = int(d_idxs[0])
            for di in d_idxs[1:]:
                di_int = int(di)
                if di_int - ce <= 3:
                    ce = di_int
                else:
                    clusters.append((cs, ce))
                    cs = ce = di_int
            clusters.append((cs, ce))
            blk_s, blk_e = max(clusters, key=lambda c: (c[1] - c[0], dark_cols[c[0] : c[1] + 1].sum()))
            if blk_s >= 3 and (len(ys) - 1 - blk_e) >= 3:
                up_slice = dark_cols[:blk_s]
                dn_slice = dark_cols[blk_e + 1 :]
                up_cands = np.flatnonzero(up_slice <= valley_thresh)
                dn_cands = np.flatnonzero(dn_slice <= valley_thresh)
                if len(up_cands) > 0 and len(dn_cands) > 0:
                    # Pick the clean valley closest to the cluster (avoids hugging the opposite staff edge)
                    up_min_i = int(up_cands[-1])
                    dn_min_i = blk_e + 1 + int(dn_cands[0])
                    stems_up = int(sb_no_bar[: up_min_i + 1, :].sum())
                    stems_dn = int(sb_no_bar[dn_min_i:, :].sum())
                    # Only adjust if clear vertical stems connect the block to one side (rules out text/dynamics)
                    if stems_dn >= 15 and stems_dn > stems_up * 1.6 and stem_hits[up_min_i] <= 4:
                        best_y = float(ys[up_min_i])
                    elif stems_up >= 15 and stems_up > stems_dn * 1.6 and stem_hits[dn_min_i] <= 4:
                        best_y = float(ys[dn_min_i])

        lines.append({
            "x0": round(xa / w, 4),
            "x1": round(xb / w, 4),
            "y": round(best_y / h, 4),
        })
    return lines


@dataclass
class CopistaOptions:
    detector: str = "28m"
    enable_preprocess: bool = False
    merge_overlapping_staves: bool = True
    enable_onset: bool = True
    onset_p: float = 0.6
    enable_rhythm: bool = True
    enable_pos_fallback: bool = True
    pos_min: int = -16
    pos_max: int = 18
    enable_text_ocr: bool = True
    strong_term_detection: bool = True
    classify_text_styles: bool = True
    custom_terms: list[str] = field(default_factory=list)
    keep_page_breaks: bool = False
    remove_slurs: bool = False
    page_range: str = ""
    enable_percussion: bool = False
    percussion_bands: dict[int, list[dict[str, float]]] = field(default_factory=dict)
    split_lines: dict[int, list[dict[str, float]]] = field(default_factory=dict)
    split_lines_notes_only: bool = True
    force_split_grand_staves: bool = True
    keep_page_time_markers: bool = False
    page_workers: int = 1


def parse_page_range(spec: str, total_pages: int) -> set[int] | None:
    """Parse '1-3, 5, 8-10' into 1-based page indices, or None when empty (all pages)."""
    text = (spec or "").strip().replace("，", ",")
    if not text:
        return None
    pages: set[int] = set()
    for part in text.split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            a_s, b_s = tok.split("-", 1)
            a, b = int(a_s.strip()), int(b_s.strip())
            lo, hi = min(a, b), max(a, b)
            for p in range(max(1, lo), min(total_pages, hi) + 1):
                pages.add(p)
        else:
            p = int(tok)
            if 1 <= p <= total_pages:
                pages.add(p)
    if not pages:
        raise ValueError(f"页码范围无效或超出总页数 1~{total_pages}: {spec}")
    return pages


def _get_evidence_model():
    global _EVIDENCE_MODEL
    if _EVIDENCE_MODEL is None:
        from copisteria import read
        from copisteria.paths import EVIDENCE

        _EVIDENCE_MODEL = read.load_model(str(EVIDENCE), "cpu")
    return _EVIDENCE_MODEL


def _apply_copisteria_env(opts: CopistaOptions) -> None:
    """Sync Copista's built-in module-level flags before invoking write.write()."""
    os.environ["COPISTERIA_DETECTOR"] = opts.detector
    os.environ["COPISTERIA_ONSET"] = "1" if opts.enable_onset else "0"
    os.environ["COPISTERIA_ONSET_P"] = str(opts.onset_p)
    os.environ["COPISTERIA_RHYTHM"] = "1" if opts.enable_rhythm else "0"

    from copisteria import write

    write.ONSET_GAPS = opts.enable_onset
    write.ONSET_P = float(opts.onset_p)
    write.RHYTHM_DECODE = opts.enable_rhythm
    global _ENABLE_STAFF_DEDUP, _SPLIT_NOTES_ONLY
    _ENABLE_STAFF_DEDUP = bool(opts.merge_overlapping_staves)
    _SPLIT_NOTES_ONLY = bool(opts.split_lines_notes_only)


def _scan_extreme_octaves(xml_path: Path) -> list[dict]:
    """Find out-of-range notes (octave <= 0 or octave >= 8) for quick inspection."""
    warnings: list[dict] = []
    root = ET.parse(xml_path).getroot()
    for part in root.findall("part"):
        pid = part.attrib.get("id", "?")
        for m in part.findall("measure"):
            mno = m.attrib.get("number", "?")
            for n in m.findall("note"):
                pitch = n.find("pitch")
                if pitch is None:
                    continue
                oct_el = pitch.find("octave")
                step_el = pitch.find("step")
                if oct_el is None or step_el is None or not oct_el.text:
                    continue
                oct_v = int(oct_el.text)
                if oct_v <= 0 or oct_v >= 8:
                    warnings.append({
                        "part": pid,
                        "measure": mno,
                        "note": f"{step_el.text}{oct_v}",
                    })
    return warnings


def _process_single_page(
    idx: int,
    png: Path,
    px: Path,
    opts: CopistaOptions,
    model: Any,
) -> tuple[int, Path, int, int]:
    """Run OMR + post-processing for a single page and write page_XXX.musicxml."""
    from copisteria import front, pipeline as cop_pipe, write
    from copisteria.revise import read_revised

    reverted_count = 0
    ocr_words_count = 0
    _install_chord_merge_guard()
    dets, cands, feats = cop_pipe.inputs(png, model)
    im = Image.open(png).convert("L")
    raw_lines = opts.split_lines.get(idx) or opts.split_lines.get(str(idx)) or []
    raw_pbands = opts.percussion_bands.get(idx) or opts.percussion_bands.get(str(idx)) or []
    manual_pbands = [
        (
            float(b.get("x0", 0.0)) * im.width,
            float(b["y0"]) * im.height,
            float(b.get("x1", 1.0)) * im.width,
            float(b["y1"]) * im.height,
        )
        for b in raw_pbands
    ]
    global _ACTIVE_SPLIT_LINES, _ACTIVE_PERC_EXCLUDE_Y
    _ACTIVE_SPLIT_LINES = [
        (float(ln["x0"]) * im.width, float(ln["x1"]) * im.width, float(ln["y"]) * im.height)
        for ln in raw_lines
    ]
    _ACTIVE_PERC_EXCLUDE_Y = [(b[1], b[3]) for b in manual_pbands]
    try:
        rd = read_revised(
            dets,
            im.width,
            im.height,
            model,
            device="cpu",
            attention=False,
            image=im,
            cands=cands,
            feats=feats,
        )
    finally:
        _ACTIVE_SPLIT_LINES = []
        _ACTIVE_PERC_EXCLUDE_Y = []

    if opts.enable_pos_fallback:
        for k, r in rd.tok.items():
            pos_rec = r.get("pos")
            if not pos_rec:
                continue
            v = pos_rec.get("v")
            if v is None:
                continue
            sym = rd.layout.syms[k] if k < len(rd.layout.syms) else None
            implied = None
            if sym is not None and 0 <= sym.staff < len(rd.layout.staves):
                st = rd.layout.staves[sym.staff]
                _, y0, y1, sp = front._band(rd.layout.syms, st, sym.cx)
                implied = round(((y0 + y1) / 2 - sym.cy) / (sp / 2))

            out_of_range = v < opts.pos_min or v > opts.pos_max
            geo_mismatch = implied is not None and abs(v - implied) >= 8
            if not out_of_range and not geo_mismatch:
                continue

            det = pos_rec.get("det")
            det_ok = (
                det is not None
                and opts.pos_min <= det <= opts.pos_max
                and abs(det) < abs(v)
                and (implied is None or abs(det - implied) <= 4)
            )
            if det_ok:
                pos_rec["v"] = det
                reverted_count += 1
            elif implied is not None and (geo_mismatch or abs(implied) < abs(v)):
                pos_rec["v"] = implied
                reverted_count += 1

    texts = None
    if opts.enable_text_ocr:
        texts = extract_page_texts(
            im,
            rd,
            dets,
            page_no=idx,
            extra_terms=opts.custom_terms,
            strong_term_detection=opts.strong_term_detection,
        )
        ocr_words_count += sum(1 for t in texts if t.get("role") != "pgFoot")

    xml_str = write.write(rd, texts=texts, image=im)
    if opts.enable_percussion or manual_pbands:
        plans = write._plan_parts(rd)
        full_sys = max(rd.layout.systems, key=lambda sy: len(sy.staves), default=None)
        pitched_ys: list[float] | None = None
        if full_sys is not None and plans:
            pitched_ys = [
                sum(rd.layout.staves[full_sys.staves[s_i]].mid for s_i in pl.staves) / len(pl.staves)
                for pl in plans
            ]
        xml_str, _ = append_percussion_parts_to_xml(
            xml_str,
            dets,
            rd,
            im.height,
            manual_bands=manual_pbands or None,
            pitched_part_ys=pitched_ys,
        )
    if opts.force_split_grand_staves:
        from app.part_mapper import split_all_grand_staves_in_xml
        xml_str = split_all_grand_staves_in_xml(xml_str)
    px.write_text(xml_str, encoding="utf-8")
    _save_page_layout_json(
        px=px,
        rd=rd,
        dets=dets,
        im_width=im.width,
        im_height=im.height,
        opts=opts,
        manual_pbands=manual_pbands,
    )
    return (idx, px, reverted_count, ocr_words_count)


def _mp_run_single_page(task: dict[str, Any]) -> tuple[int, str, int, int]:
    """Top-level multiprocessing worker for parallel page OMR."""
    try:
        import torch
        torch.set_num_threads(max(1, int(task.get("threads", 2))))
    except Exception:
        pass
    opts = CopistaOptions(**task["opts"])
    _install_staff_dedup()
    _install_systems_staff_rescue()
    _install_assign_guard()
    _install_chord_merge_guard()
    _apply_copisteria_env(opts)
    model = _get_evidence_model()
    idx, px, rev, ocr = _process_single_page(
        int(task["idx"]),
        Path(task["png"]),
        Path(task["px"]),
        opts,
        model,
    )
    return (idx, str(px), rev, ocr)


def _mp_rescan_single_strip(task: dict[str, Any]) -> dict[str, Any]:
    """Top-level multiprocessing worker for parallel single-strip rescan."""
    try:
        import torch
        torch.set_num_threads(max(1, int(task.get("threads", 2))))
    except Exception:
        pass
    opts = CopistaOptions(**task["opts"])
    res = rescan_single_staff_strip(
        png_path=Path(task["png_path"]),
        page_xml_path=Path(task["page_xml_path"]),
        opts=opts,
        page_no=int(task["page_no"]),
        sys_idx=int(task["sys_idx"]),
        page_part_idx=int(task["page_part_idx"]),
        staff_no_in_part=int(task["staff_no_in_part"]),
        work_dir=Path(task["work_dir"]),
        is_grand_staff=bool(task["is_grand_staff"]),
        page_part_idx_2=task.get("page_part_idx_2"),
        expected_time_sigs=task.get("expected_time_sigs"),
    )
    return {"gk": task["gk"], "res": res}


def run_copista_job(
    png_paths: list[Path],
    out_dir: Path,
    opts: CopistaOptions,
    progress_cb: Callable[[int, int, str], None] | None = None,
    only_pages: set[int] | None = None,
) -> dict:
    """Run Copista-28m/2m across pages (reusing .dets_*.json if cached) and merge MusicXML."""
    from dataclasses import asdict
    import concurrent.futures
    import multiprocessing

    t0 = time.perf_counter()
    _install_staff_dedup()
    _install_systems_staff_rescue()
    _install_assign_guard()
    _install_chord_merge_guard()
    _apply_copisteria_env(opts)

    out_dir.mkdir(parents=True, exist_ok=True)
    total = len(png_paths)
    selected_set = parse_page_range(opts.page_range, total)
    work_total = len(selected_set) if selected_set is not None else total
    done_work = 0
    page_results: dict[int, Path] = {}
    pending_pages: list[tuple[int, Path, Path]] = []
    skipped_non_music_pages: list[dict] = []
    reverted_total = 0
    ocr_words_total = 0

    # Screen out cover / blank / pure-text / copyright pages BEFORE running OMR transcription
    from app.score_roster import classify_page_music_local

    candidate_pages: list[tuple[int, Path, Path]] = []
    for idx, png in enumerate(png_paths, start=1):
        if selected_set is not None and idx not in selected_set:
            continue
        px = out_dir / f"page_{idx:03d}.musicxml"
        if only_pages is not None and idx not in only_pages and px.exists():
            page_results[idx] = px
            done_work += 1
            continue
        candidate_pages.append((idx, png, px))

    if candidate_pages and only_pages is None:
        if progress_cb:
            progress_cb(done_work, work_total, f"正在筛查封面、空白与纯文字页（共 {len(candidate_pages)} 页）...")
        kept_candidates: list[tuple[int, Path, Path]] = []
        for idx, png, px in candidate_pages:
            try:
                cls = classify_page_music_local(png)
            except Exception:
                cls = {"is_music_page": True, "category": "music", "category_zh": "乐谱正文页", "reason": ""}
            if cls.get("is_music_page", True):
                kept_candidates.append((idx, png, px))
            else:
                skipped_non_music_pages.append({
                    "page_no": idx,
                    "category": cls.get("category") or "non_music",
                    "category_zh": cls.get("category_zh") or "非乐谱页",
                    "reason": cls.get("reason") or "非乐谱页，已自动跳过",
                })
        # Safety net: only apply filter if at least 1 music page remains (or existing page_results exist)
        if kept_candidates or page_results:
            pending_pages.extend(kept_candidates)
            work_total = len(page_results) + len(pending_pages)
            if skipped_non_music_pages and progress_cb:
                sk_str = "、".join(f"第{x['page_no']}页({x['category_zh']})" for x in skipped_non_music_pages[:6])
                if len(skipped_non_music_pages) > 6:
                    sk_str += f"等{len(skipped_non_music_pages)}页"
                progress_cb(done_work, work_total, f"已筛除 {len(skipped_non_music_pages)} 页非乐谱内容（{sk_str}），仅转录 {work_total} 页正文...")
        else:
            skipped_non_music_pages.clear()
            pending_pages.extend(candidate_pages)
    else:
        pending_pages.extend(candidate_pages)

    workers = max(1, min(8, int(getattr(opts, "page_workers", 1) or 1)))
    if pending_pages:
        if workers <= 1 or len(pending_pages) <= 1:
            model = _get_evidence_model()
            for idx, png, px in pending_pages:
                if progress_cb:
                    progress_cb(done_work, work_total, f"正在处理第 {idx}/{total} 页: {png.name}")
                _, out_px, rev, ocr = _process_single_page(idx, png, px, opts, model)
                page_results[idx] = out_px
                reverted_total += rev
                ocr_words_total += ocr
                done_work += 1
        else:
            use_workers = min(workers, len(pending_pages))
            if progress_cb:
                progress_cb(done_work, work_total, f"正在以 {use_workers} 页并行识别（共 {len(pending_pages)} 页待扫）...")
            opts_dict = asdict(opts)
            threads_per = max(1, min(3, (os.cpu_count() or 6) // use_workers))
            mp_ctx = multiprocessing.get_context("spawn")
            with concurrent.futures.ProcessPoolExecutor(max_workers=use_workers, mp_context=mp_ctx) as pool:
                fut_map = {
                    pool.submit(
                        _mp_run_single_page,
                        {
                            "idx": idx,
                            "png": str(png),
                            "px": str(px),
                            "opts": opts_dict,
                            "threads": threads_per,
                        },
                    ): (idx, png)
                    for idx, png, px in pending_pages
                }
                for fut in concurrent.futures.as_completed(fut_map):
                    idx_done, px_str, rev, ocr = fut.result()
                    page_results[idx_done] = Path(px_str)
                    reverted_total += rev
                    ocr_words_total += ocr
                    done_work += 1
                    if progress_cb:
                        progress_cb(done_work, work_total, f"已完成第 {idx_done}/{total} 页（{done_work}/{work_total}）")

    page_xmls = [page_results[i] for i in sorted(page_results)]

    if progress_cb:
        progress_cb(work_total, work_total, "正在合并整曲 MusicXML...")

    merged_path = out_dir / "merged.musicxml"
    merge_info = merge_musicxml_pages(
        page_xmls,
        merged_path,
        keep_page_breaks=opts.keep_page_breaks,
        remove_slurs=opts.remove_slurs,
        classify_text_styles=opts.classify_text_styles,
        keep_page_time_markers=opts.keep_page_time_markers,
    )
    ext_warnings = _scan_extreme_octaves(merged_path)
    elapsed = round(time.perf_counter() - t0, 2)

    return {
        "elapsed_sec": elapsed,
        "pages": len(page_xmls),
        "parts": merge_info["parts"],
        "measures_per_part": merge_info["measures_per_part"],
        "global_divisions": merge_info["global_divisions"],
        "slurs_removed": merge_info["slurs_removed"],
        "reverted_pos_count": reverted_total,
        "ocr_words_count": ocr_words_total,
        "text_style_counts": merge_info["text_style_counts"],
        "extreme_octave_warnings": ext_warnings,
        "merged_file": merged_path.name,
        "page_files": [p.name for p in page_xmls],
        "skipped_non_music_pages": skipped_non_music_pages,
    }


def _save_strip_crop(im: Image.Image, y0: float, y1: float, dst: Path, max_w: int = 2400) -> None:
    """Crop a full-width horizontal staff strip and save a high-clarity JPEG."""
    w, h = im.width, im.height
    cy0 = max(0, int(round(y0)))
    cy1 = min(h, max(cy0 + 8, int(round(y1))))
    crop = im.crop((0, cy0, w, cy1)).convert("RGB")
    if crop.width > max_w:
        nh = max(8, int(round(crop.height * (max_w / crop.width))))
        crop = crop.resize((max_w, nh), Image.Resampling.LANCZOS)
    dst.parent.mkdir(parents=True, exist_ok=True)
    crop.save(dst, format="JPEG", quality=90)


def generate_page_part_strips(
    png_path: Path,
    strips_dir: Path,
    opts: CopistaOptions,
    page_no: int = 1,
) -> dict[str, dict[str, str]]:
    """Generate per-part horizontal strip JPEGs from the fullest system on a page."""
    from types import SimpleNamespace
    from copisteria import front, pipeline as cop_pipe, write
    from app.percussion_decoder import detect_percussion_bands

    _install_staff_dedup()
    _install_systems_staff_rescue()
    global _ENABLE_STAFF_DEDUP, _ACTIVE_PERC_EXCLUDE_Y
    _ENABLE_STAFF_DEDUP = bool(opts.merge_overlapping_staves)

    dets, cands, _ = cop_pipe.inputs(png_path)
    im = Image.open(png_path).convert("L")
    raw_pbands = opts.percussion_bands.get(page_no) or opts.percussion_bands.get(str(page_no)) or []
    manual_pbands = [
        (
            float(b.get("x0", 0.0)) * im.width,
            float(b["y0"]) * im.height,
            float(b.get("x1", 1.0)) * im.width,
            float(b["y1"]) * im.height,
        )
        for b in raw_pbands
    ]
    _ACTIVE_PERC_EXCLUDE_Y = [(b[1], b[3]) for b in manual_pbands]
    try:
        lay = front.build(dets, im.width, im.height, image=im, cands=cands)
    finally:
        _ACTIVE_PERC_EXCLUDE_Y = []

    if not lay.systems or not lay.staves:
        return {}

    tok = {
        s.i: {"real": {"p": getattr(s, "p", 1.0)}, "cls": {"v": s.cls}}
        for s in lay.syms
        if s.cls == "grpSym_brace"
    }
    plans = write._plan_parts(SimpleNamespace(layout=lay, tok=tok))
    full_sys = max(lay.systems, key=lambda sy: len(sy.staves))

    entries: list[tuple[float, dict[str, Any]]] = []
    for pl in plans:
        st_indices = [full_sys.staves[s_i] for s_i in pl.staves]
        sts = [lay.staves[i] for i in st_indices]
        if opts.force_split_grand_staves and len(sts) > 1:
            for st in sts:
                entries.append((st.mid, {"y0": st.y0 - 3.2 * st.sp, "y1": st.y1 + 3.2 * st.sp}))
            continue
        y_mid = sum(st.mid for st in sts) / len(sts)
        sp = sts[0].sp
        y0 = sts[0].y0 - 3.2 * sp
        y1 = sts[-1].y1 + 3.2 * sp
        item: dict[str, Any] = {"y0": y0, "y1": y1}
        if len(sts) == 2:
            gap_mid = 0.5 * (sts[0].y1 + sts[1].y0)
            item["s1"] = (sts[0].y0 - 3.2 * sts[0].sp, min(gap_mid + 0.6 * sts[0].sp, sts[1].y0))
            item["s2"] = (max(gap_mid - 0.6 * sts[1].sp, sts[0].y1), sts[1].y1 + 3.2 * sts[1].sp)
        entries.append((y_mid, item))

    if opts.enable_percussion or manual_pbands:
        pbands = detect_percussion_bands(dets, lay.staves, im.height, manual_bands=manual_pbands or None)
        for pb in pbands:
            sp_p = pb.get("sp", lay.sp or 12.0)
            entries.append((
                pb["y_center"],
                {"y0": pb["y0"] - 1.5 * sp_p, "y1": pb["y1"] + 1.5 * sp_p},
            ))

    entries.sort(key=lambda x: x[0])
    out: dict[str, dict[str, str]] = {}
    for p_idx, (_, item) in enumerate(entries, start=1):
        pid = f"P{p_idx}"
        fname = f"p{page_no:03d}_{pid}.jpg"
        _save_strip_crop(im, item["y0"], item["y1"], strips_dir / fname)
        rec: dict[str, str] = {"file": fname}
        if "s1" in item and "s2" in item:
            f1 = f"p{page_no:03d}_{pid}_s1.jpg"
            f2 = f"p{page_no:03d}_{pid}_s2.jpg"
            _save_strip_crop(im, item["s1"][0], item["s1"][1], strips_dir / f1)
            _save_strip_crop(im, item["s2"][0], item["s2"][1], strips_dir / f2)
            rec["s1_file"] = f1
            rec["s2_file"] = f2
        out[pid] = rec
    return out


def _locate_measure_in_strip(
    strip_im: Image.Image,
    measure_in_sys: int,
    measures_in_sys: int,
) -> tuple[int, int, list[int]]:
    """Detect barlines inside a single-staff strip and return (x0, x1, barlines) for measure_in_sys (0-based)."""
    import numpy as np

    gray = np.asarray(strip_im.convert("L"))
    h, w = gray.shape
    if h < 10 or w < 30:
        return (0, w, [])

    dark = gray < 175
    row_cov = dark.mean(axis=1)
    peak = float(row_cov.max())
    staff_rows = np.where(row_cov >= max(0.25, peak * 0.45))[0]
    if len(staff_rows) >= 2:
        y_top = int(staff_rows[0])
        y_bot = int(staff_rows[-1])
    else:
        y_top = int(h * 0.25)
        y_bot = int(h * 0.75)

    if y_bot - y_top < 8:
        y_top = max(0, y_top - 6)
        y_bot = min(h - 1, y_bot + 6)
    staff_h = max(12, y_bot - y_top + 1)

    band = dark[y_top : y_bot + 1, :]
    # Strict vertical continuity check (>= 88% of staff height) to reject stems/clefs
    dilated = band.copy()
    if w > 2:
        dilated[:, 1:] |= band[:, :-1]
        dilated[:, :-1] |= band[:, 1:]
    col_cov = dilated.mean(axis=0)

    is_bar = col_cov >= 0.88
    max_bar_w = max(6, int(round(staff_h * 0.22)))
    raw_centers: list[int] = []
    in_run = False
    run_s = 0
    for x in range(w):
        if is_bar[x] and not in_run:
            in_run = True
            run_s = x
        elif not is_bar[x] and in_run:
            in_run = False
            run_e = x - 1
            if (run_e - run_s + 1) <= max_bar_w:
                raw_centers.append((run_s + run_e) // 2)
    if in_run and (w - run_s) <= max_bar_w:
        raw_centers.append((run_s + w - 1) // 2)

    m_cnt = max(1, measures_in_sys)
    m_idx = max(0, min(measure_in_sys, m_cnt - 1))

    # Merge double barlines / brackets that are much closer than a normal measure width
    min_merge = max(12, int(round(min(staff_h * 0.45, w / (m_cnt * 3.2)))))
    bars: list[int] = []
    for xc in raw_centers:
        if not bars or (xc - bars[-1]) > min_merge:
            bars.append(xc)

    # Pick M + 1 boundaries cleanly between barlines (no extra adjacent measure bleed)
    if len(bars) == m_cnt + 1:
        x_l, x_r = bars[m_idx], bars[m_idx + 1]
    elif len(bars) > m_cnt + 1:
        # Extra vertical lines (brace, clef/time artifacts) are almost always on the far left;
        # taking the rightmost (m_cnt + 1) barlines aligns measures from the final barline backwards.
        trimmed = bars[-(m_cnt + 1) :]
        x_l, x_r = trimmed[m_idx], trimmed[m_idx + 1]
    elif len(bars) >= 2 and (bars[-1] - bars[0]) > w * 0.35:
        x_start = bars[0]
        x_end = bars[-1]
        est_w = (x_end - x_start) / m_cnt
        bounds: list[int] = []
        for k in range(m_cnt + 1):
            target = x_start + est_w * k
            best_b = min(bars, key=lambda b: abs(b - target))
            if abs(best_b - target) <= est_w * 0.35:
                bounds.append(best_b)
            else:
                bounds.append(int(round(target)))
        x_l = bounds[m_idx]
        x_r = max(x_l + 20, bounds[m_idx + 1])
    else:
        x_start = int(round(w * 0.08))
        x_end = int(round(w * 0.97))
        span = max(20.0, (x_end - x_start) / m_cnt)
        x_l = int(round(x_start + span * m_idx))
        x_r = int(round(x_start + span * (m_idx + 1)))

    # Tight padding just to keep the left & right barline strokes visible without bleeding into neighbor measures
    pad_x = 4
    cx0 = max(0, x_l - pad_x)
    cx1 = min(w, x_r + pad_x)
    if cx1 <= cx0 + 20:
        cx0, cx1 = 0, w
    return (cx0, cx1, bars)


def _save_page_layout_json(
    px: Path,
    rd: Any,
    dets: Any,
    im_width: int,
    im_height: int,
    opts: CopistaOptions,
    manual_pbands: list[Any],
) -> None:
    """Persist per-system raw part staff coordinates (y0, y1, sp) aligned with page_XXX.musicxml."""
    import json
    from copisteria import write
    from app.percussion_decoder import detect_percussion_bands

    layout = rd.layout
    if not layout.systems or not layout.staves:
        return

    systems_sorted = sorted(layout.systems, key=lambda sy: layout.staves[sy.staves[0]].y0)
    plans = write._plan_parts(rd)
    pbands = (
        detect_percussion_bands(dets, layout.staves, im_height, manual_bands=manual_pbands or None)
        if (opts.enable_percussion or manual_pbands)
        else []
    )

    systems_out: list[dict[str, Any]] = []
    for sy_idx, sy in enumerate(systems_sorted):
        entries: list[tuple[float, list[dict[str, float]]]] = []
        for pl in plans:
            sts = [layout.staves[sy.staves[s_i]] for s_i in pl.staves if s_i < len(sy.staves)]
            if not sts:
                continue
            st_dicts = [{"y0": float(st.y0), "y1": float(st.y1), "sp": float(st.sp)} for st in sts]
            if opts.force_split_grand_staves and len(st_dicts) > 1:
                for sd, st in zip(st_dicts, sts):
                    entries.append((float(st.mid), [sd]))
            else:
                entries.append((sum(float(st.mid) for st in sts) / len(sts), st_dicts))

        if pbands:
            sys_sts_sorted = sorted([layout.staves[i] for i in sy.staves], key=lambda s: s.y0)
            sys_y0 = sys_sts_sorted[0].y0 - 6.0 * sys_sts_sorted[0].sp
            sys_y1 = sys_sts_sorted[-1].y1 + 6.0 * sys_sts_sorted[-1].sp
            for pb in pbands:
                yc = float(pb["y_center"])
                sp_p = float(pb.get("sp", layout.sp or 12.0))
                if len(systems_sorted) <= 1 or (sys_y0 <= yc <= sys_y1):
                    if not any(abs(0.5 * (sd["y0"] + sd["y1"]) - yc) < 1.5 * sp_p for _, sds in entries for sd in sds):
                        entries.append((yc, [{"y0": float(pb["y0"]), "y1": float(pb["y1"]), "sp": sp_p}]))

        entries.sort(key=lambda x: x[0])
        measure_boxes: list[list[float]] = []
        if sy.staves:
            ref_k = max(
                sy.staves,
                key=lambda k: (
                    sum(not layout.syms[i].synthetic for i in layout.staves[k].bars),
                    -sum(layout.syms[i].synthetic for i in layout.staves[k].bars),
                ),
            )
            for bi in layout.staves[ref_k].bars:
                if 0 <= bi < len(layout.syms):
                    bx0, _, bx1, _ = layout.syms[bi].box
                    measure_boxes.append([float(bx0), float(bx1)])
        systems_out.append({
            "sys_idx": sy_idx,
            "measure_boxes": measure_boxes,
            "parts": [{"part_idx": i, "staves": sds} for i, (_, sds) in enumerate(entries)],
        })

    layout_path = px.with_suffix(".layout.json")
    layout_path.write_text(
        json.dumps({"width": int(im_width), "height": int(im_height), "systems": systems_out}, ensure_ascii=False),
        encoding="utf-8",
    )


def _load_page_layout_staves(
    page_xml_path: Path,
    sys_idx: int,
    page_part_idx: int,
    staff_no_in_part: int,
    is_grand_staff: bool = False,
    page_part_idx_2: int | None = None,
) -> tuple[Any, Any] | None:
    """Load saved (st, st2) staff coordinates from page_XXX.layout.json if available."""
    import json
    from types import SimpleNamespace

    layout_path = page_xml_path.with_suffix(".layout.json")
    if not layout_path.exists():
        return None
    try:
        data = json.loads(layout_path.read_text(encoding="utf-8"))
        systems = data.get("systems") or []
        if not systems or not (0 <= sys_idx < len(systems)):
            return None
        parts = systems[sys_idx].get("parts") or []
        if not (0 <= page_part_idx < len(parts)):
            return None
        sts1 = [SimpleNamespace(**sd) for sd in (parts[page_part_idx].get("staves") or [])]
        if not sts1:
            return None
        st2 = None
        if is_grand_staff:
            st = sts1[0]
            if page_part_idx_2 is not None and 0 <= page_part_idx_2 < len(parts):
                sts2 = [SimpleNamespace(**sd) for sd in (parts[page_part_idx_2].get("staves") or [])]
                if sts2:
                    st2 = sts2[-1]
            elif len(sts1) >= 2:
                st2 = sts1[-1]
        else:
            st = sts1[min(max(0, staff_no_in_part - 1), len(sts1) - 1)]
        return (st, st2)
    except Exception:
        return None


def _load_page_layout_measure_boxes(page_xml_path: Path, sys_idx: int) -> list[tuple[float, float]] | None:
    """Load saved (x0, x1) measure boxes for sys_idx from page_XXX.layout.json if available."""
    import json

    layout_path = page_xml_path.with_suffix(".layout.json")
    if not layout_path.exists():
        return None
    try:
        data = json.loads(layout_path.read_text(encoding="utf-8"))
        systems = data.get("systems") or []
        if not systems or not (0 <= sys_idx < len(systems)):
            return None
        raw = systems[sys_idx].get("measure_boxes") or []
        if len(raw) < 2:
            return None
        return [(float(b[0]), float(b[1])) for b in raw]
    except Exception:
        return None


def _build_sys_part_entries(
    lay: Any,
    sys_obj: Any,
    dets: Any,
    im_height: int,
    opts: CopistaOptions,
    page_no: int,
) -> list[tuple[float, list[Any]]]:
    """Build y-ordered part entries for one system, including percussion single-line staves."""
    from types import SimpleNamespace
    from copisteria import write
    from app.percussion_decoder import detect_percussion_bands

    tok = {
        s.i: {"real": {"p": getattr(s, "p", 1.0)}, "cls": {"v": s.cls}}
        for s in lay.syms
        if getattr(s, "cls", "") == "grpSym_brace"
    }
    plans = write._plan_parts(SimpleNamespace(layout=lay, tok=tok))
    sys_st_set = set(sys_obj.staves)
    sys_sts_sorted = sorted([lay.staves[i] for i in sys_obj.staves], key=lambda s: s.y0)
    sys_y0 = sys_sts_sorted[0].y0 - 6.0 * sys_sts_sorted[0].sp
    sys_y1 = sys_sts_sorted[-1].y1 + 6.0 * sys_sts_sorted[-1].sp

    entries: list[tuple[float, list[Any]]] = []
    for pl in plans:
        st_indices = [sys_obj.staves[s_i] for s_i in pl.staves if s_i < len(sys_obj.staves)]
        sts = [lay.staves[i] for i in st_indices if i in sys_st_set]
        if not sts:
            continue
        if opts.force_split_grand_staves and len(sts) > 1:
            for st in sts:
                entries.append((st.mid, [st]))
        else:
            y_mid = sum(st.mid for st in sts) / len(sts)
            entries.append((y_mid, sts))

    raw_pbands = opts.percussion_bands.get(page_no) or opts.percussion_bands.get(str(page_no)) or []
    manual_pbands = [
        (
            float(b.get("x0", 0.0)) * getattr(lay, "width", 1.0),
            float(b["y0"]) * im_height,
            float(b.get("x1", 1.0)) * getattr(lay, "width", 1.0),
            float(b["y1"]) * im_height,
        )
        for b in raw_pbands
    ]
    if opts.enable_percussion or manual_pbands:
        pbands = detect_percussion_bands(dets, lay.staves, im_height, manual_bands=manual_pbands or None)
        for pb in pbands:
            yc = pb["y_center"]
            if len(lay.systems) <= 1 or (sys_y0 <= yc <= sys_y1):
                sp_p = pb.get("sp", lay.sp or 12.0)
                if any(abs(getattr(st, "mid", 0.5 * (st.y0 + st.y1)) - yc) < 1.5 * sp_p for _, sts in entries for st in sts):
                    continue
                entries.append((yc, [SimpleNamespace(y0=pb["y0"], y1=pb["y1"], sp=sp_p)]))

    entries.sort(key=lambda x: x[0])
    return entries


def crop_measure_from_page(
    png_path: Path,
    page_xml_path: Path,
    out_png_path: Path,
    opts: CopistaOptions,
    page_no: int = 1,
    local_measure_idx: int = 1,
    page_part_idx: int = 0,
    staff_no_in_part: int = 1,
    strips_dir: Path | None = None,
) -> dict[str, Any]:
    """Crop the full single-staff horizontal strip from the page (reusing part_strips when valid)."""
    import xml.etree.ElementTree as ET
    from copisteria import front, pipeline as cop_pipe, write
    from types import SimpleNamespace

    # Parse system breakdown from the single-page MusicXML
    sys_counts: list[int] = []
    try:
        root = ET.parse(page_xml_path).getroot()
        first_part = root.find("part")
        if first_part is not None:
            cur_cnt = 0
            for m in first_part.findall("measure"):
                pr = m.find("print")
                if cur_cnt > 0 and pr is not None and (pr.get("new-system") == "yes" or pr.get("new-page") == "yes"):
                    sys_counts.append(cur_cnt)
                    cur_cnt = 0
                cur_cnt += 1
            if cur_cnt > 0:
                sys_counts.append(cur_cnt)
    except Exception:
        pass

    sys_idx = 0
    m_in_sys = max(0, local_measure_idx - 1)
    m_total_in_sys = max(1, sum(sys_counts) if sys_counts else local_measure_idx)
    if sys_counts:
        rem = max(0, local_measure_idx - 1)
        for idx, cnt in enumerate(sys_counts):
            if rem < cnt or idx == len(sys_counts) - 1:
                sys_idx = idx
                m_in_sys = min(rem, max(0, cnt - 1))
                m_total_in_sys = max(1, cnt)
                break
            rem -= cnt

    _install_staff_dedup()
    _install_systems_staff_rescue()
    global _ENABLE_STAFF_DEDUP, _ACTIVE_PERC_EXCLUDE_Y
    _ENABLE_STAFF_DEDUP = bool(opts.merge_overlapping_staves)

    dets, cands, _ = cop_pipe.inputs(png_path)
    im = Image.open(png_path).convert("RGB")
    raw_pbands = opts.percussion_bands.get(page_no) or opts.percussion_bands.get(str(page_no)) or []
    _ACTIVE_PERC_EXCLUDE_Y = [
        (float(b["y0"]) * im.height, float(b["y1"]) * im.height)
        for b in raw_pbands
    ]
    try:
        lay = front.build(dets, im.width, im.height, image=im.convert("L"), cands=cands)
    finally:
        _ACTIVE_PERC_EXCLUDE_Y = []

    if not lay.systems or not lay.staves:
        out_png_path.parent.mkdir(parents=True, exist_ok=True)
        im.save(out_png_path, format="PNG")
        return {"x0": 0, "y0": 0, "x1": im.width, "y1": im.height, "width": im.width, "height": im.height, "sys_idx": 1, "measure_in_sys": m_in_sys + 1, "measures_in_sys": m_total_in_sys}

    systems_sorted = sorted(lay.systems, key=lambda sy: lay.staves[sy.staves[0]].y0)
    sys_obj = systems_sorted[min(sys_idx, len(systems_sorted) - 1)]
    saved_sts = _load_page_layout_staves(
        page_xml_path, sys_idx, page_part_idx, staff_no_in_part, is_grand_staff=False
    )
    if saved_sts is not None:
        st = saved_sts[0]
    else:
        part_entries = _build_sys_part_entries(lay, sys_obj, dets, im.height, opts, page_no)

        if part_entries and 0 <= page_part_idx < len(part_entries):
            sts = part_entries[page_part_idx][1]
            st = sts[min(max(0, staff_no_in_part - 1), len(sts) - 1)]
        else:
            sys_sts = sorted([lay.staves[i] for i in sys_obj.staves], key=lambda s: s.y0)
            st = sys_sts[min(max(0, page_part_idx), len(sys_sts) - 1)]

    cy0 = max(0, int(round(st.y0 - 3.5 * st.sp)))
    cy1 = min(im.height, int(round(st.y1 + 3.5 * st.sp)))

    # Use copisteria vision detector barLine symbols across all staves in this system
    sys_sts_all = sorted([lay.staves[i] for i in sys_obj.staves], key=lambda s: s.y0)
    sys_top = sys_sts_all[0].y0 - 2.5 * sys_sts_all[0].sp
    sys_bot = sys_sts_all[-1].y1 + 2.5 * sys_sts_all[-1].sp
    raw_bar_xs: list[float] = []
    for sym in lay.syms:
        cls_l = (getattr(sym, "cls", "") or "").lower()
        if "barline" in cls_l:
            sx = float(getattr(sym, "cx", 0.0) or 0.0)
            sy = float(getattr(sym, "cy", 0.0) or 0.0)
            if sx > 0 and sys_top <= sy <= sys_bot:
                raw_bar_xs.append(sx)
    raw_bar_xs.sort()

    clusters: list[list[float]] = []
    cluster_gap = max(18.0, st.sp * 1.6)
    for x in raw_bar_xs:
        if not clusters or (x - clusters[-1][-1]) > cluster_gap:
            clusters.append([x])
        else:
            clusters[-1].append(x)

    if len(sys_sts_all) >= 3:
        voted = [sum(c) / len(c) for c in clusters if len(c) >= 2]
        bar_xs = voted if len(voted) >= 2 else [sum(c) / len(c) for c in clusters]
    else:
        bar_xs = [sum(c) / len(c) for c in clusters]

    m_cnt = max(1, m_total_in_sys)
    m_idx = max(0, min(m_in_sys, m_cnt - 1))
    if len(bar_xs) == m_cnt + 1:
        x_l, x_r = bar_xs[m_idx], bar_xs[m_idx + 1]
    elif len(bar_xs) > m_cnt + 1:
        trimmed = bar_xs[-(m_cnt + 1) :]
        x_l, x_r = trimmed[m_idx], trimmed[m_idx + 1]
    elif len(bar_xs) >= 2:
        x_start, x_end = bar_xs[0], bar_xs[-1]
        est_w = (x_end - x_start) / m_cnt
        bounds: list[float] = []
        for k in range(m_cnt + 1):
            target = x_start + est_w * k
            best_b = min(bar_xs, key=lambda b: abs(b - target))
            bounds.append(best_b if abs(best_b - target) <= est_w * 0.35 else target)
        x_l = bounds[m_idx]
        x_r = max(x_l + 20.0, bounds[m_idx + 1])
    else:
        strip_im = im.crop((0, cy0, im.width, cy1))
        x_l, x_r, _ = _locate_measure_in_strip(strip_im, m_idx, m_cnt)

    pad_x = 5
    cx0 = max(0, int(round(x_l - pad_x)))
    cx1 = min(im.width, int(round(x_r + pad_x)))
    if cx1 <= cx0 + 20:
        cx0, cx1 = 0, im.width

    m_crop = im.crop((cx0, cy0, cx1, cy1))
    out_png_path.parent.mkdir(parents=True, exist_ok=True)
    m_crop.save(out_png_path, format="PNG")
    return {
        "x0": cx0,
        "y0": cy0,
        "x1": cx1,
        "y1": cy1,
        "width": m_crop.width,
        "height": m_crop.height,
        "sys_idx": sys_idx + 1,
        "measure_in_sys": m_in_sys + 1,
        "measures_in_sys": m_total_in_sys,
        "barlines_found": len(bar_xs),
    }


def _parse_page_system_breakdown(page_xml_path: Path) -> list[int]:
    import xml.etree.ElementTree as ET

    sys_counts: list[int] = []
    try:
        root = ET.parse(page_xml_path).getroot()
        first_part = root.find("part")
        if first_part is not None:
            cur_cnt = 0
            for m in first_part.findall("measure"):
                pr = m.find("print")
                if cur_cnt > 0 and pr is not None and (pr.get("new-system") == "yes" or pr.get("new-page") == "yes"):
                    sys_counts.append(cur_cnt)
                    cur_cnt = 0
                cur_cnt += 1
            if cur_cnt > 0:
                sys_counts.append(cur_cnt)
    except Exception:
        pass
    return sys_counts


def _key_alter_for_step(step: str, fifths: int) -> int:
    if fifths > 0:
        sharps = ["F", "C", "G", "D", "A", "E", "B"][:fifths]
        return 1 if step in sharps else 0
    if fifths < 0:
        flats = ["B", "E", "A", "D", "G", "C", "F"][:-fifths]
        return -1 if step in flats else 0
    return 0


def extract_merged_time_sigs(
    merged_xml_path: Path,
    part_id: str,
    start_m: int,
    count: int,
) -> dict[int, tuple[int, int]]:
    """Extract authoritative (beats, beat_type) per system measure (1..count) from merged.musicxml."""
    out: dict[int, tuple[int, int]] = {}
    try:
        root = ET.parse(merged_xml_path).getroot()
        part = root.find(f"part[@id='{part_id}']")
        if part is None:
            return out
        beats, beat_type = 4, 4
        end_m = start_m + max(1, count) - 1
        for m in part.findall("measure"):
            t_el = m.find("attributes/time")
            if t_el is not None:
                b_el = t_el.find("beats")
                bt_el = t_el.find("beat-type")
                if b_el is not None and b_el.text and bt_el is not None and bt_el.text:
                    beats = int(b_el.text.strip())
                    beat_type = int(bt_el.text.strip())
            mn_str = m.attrib.get("number", "")
            if mn_str.isdigit():
                mn = int(mn_str)
                if start_m <= mn <= end_m:
                    out[mn - start_m + 1] = (beats, beat_type)
                elif mn > end_m:
                    break
    except Exception:
        pass
    return out


def _rebuild_cross_staff_beaming_measures(
    xml_str: str,
    rd: Any,
    expected_time_sigs: dict[int, tuple[int, int]] | None = None,
) -> str:
    """Safely rebuild grand-staff rescan measures that contain middle-gap cross-staff beaming.

    Gated strictly on:
    - 2-staff grand staff in rd.layout.staves
    - Middle-gap beams bridging notes on both staff 0 and staff 1
    - Exact beat-group coverage with zero ungrouped notes/rests and exact bar duration
    Any failure or ambiguity preserves the original measure untouched.
    """
    try:
        lay = getattr(rd, "layout", None)
        if lay is None or len(getattr(lay, "staves", [])) != 2:
            return xml_str
        st0, st1 = lay.staves[0], lay.staves[1]
        syms = list(getattr(lay, "syms", []))
        if not syms:
            return xml_str

        gap_y0 = st0.y1 - 0.5 * st0.sp
        gap_y1 = st1.y0 + 0.5 * st1.sp
        if gap_y1 <= gap_y0:
            return xml_str

        root = ET.fromstring(xml_str)
        part = root.find("part")
        if part is None:
            return xml_str

        cur_div = 4
        cur_beats = 4
        cur_beat_type = 4
        time_inferred = False
        cur_fifths = 0
        cur_clefs: dict[int, tuple[str, int]] = {1: ("G", 2), 2: ("F", 4)}
        changed = False

        accid_map = {
            "accid_sharp": 1,
            "accid_flat": -1,
            "accid_natural": 0,
            "accid_double_sharp": 2,
            "accid_double_flat": -2,
        }
        accid_name = {1: "sharp", -1: "flat", 0: "natural", 2: "double-sharp", -2: "double-flat"}
        type_from_div = {}  # filled per measure based on cur_div

        for meas in part.findall("measure"):
            b_idx = int(meas.attrib.get("number", "1")) - 1

            # Track attributes in order (clefs may appear mid-measure in previous bars too)
            for child in list(meas):
                if child.tag != "attributes":
                    continue
                dv_el = child.find("divisions")
                if dv_el is not None and dv_el.text:
                    cur_div = int(dv_el.text.strip())
                k_el = child.find("key/fifths")
                if k_el is not None and k_el.text:
                    cur_fifths = int(k_el.text.strip())
                t_el = child.find("time")
                if t_el is not None:
                    b_el = t_el.find("beats")
                    bt_el = t_el.find("beat-type")
                    if b_el is not None and b_el.text and bt_el is not None and bt_el.text:
                        cur_beats = int(b_el.text.strip())
                        cur_beat_type = int(bt_el.text.strip())
                        time_inferred = t_el.attrib.get("print-object") == "no"
                for cl in child.findall("clef"):
                    num = int(cl.attrib.get("number", "1"))
                    sg = cl.findtext("sign") or "G"
                    ln = int(cl.findtext("line") or ("4" if sg == "F" else "2"))
                    cur_clefs[num] = (sg, ln)

            # Gate 3: detect middle-gap cross-staff beams in this bar
            bar_beams = sorted(
                [
                    s for s in syms
                    if s.bar == b_idx and s.fam == "beam" and gap_y0 <= s.cy <= gap_y1
                ],
                key=lambda b: b.box[0],
            )
            eff_beats = cur_beats
            eff_beat_type = cur_beat_type
            if time_inferred:
                if expected_time_sigs and (b_idx + 1) in expected_time_sigs:
                    eff_beats, eff_beat_type = expected_time_sigs[b_idx + 1]
                elif len(bar_beams) in (2, 3, 4) and (len(bar_beams) > cur_beats or cur_beat_type != 4):
                    eff_beats = len(bar_beams)
                    eff_beat_type = 4
            if not bar_beams or len(bar_beams) > eff_beats:
                continue

            bar_notes = [s for s in syms if s.bar == b_idx and s.fam == "note" and s.staff in (0, 1)]
            bar_rests = [s for s in syms if s.bar == b_idx and s.fam == "rest" and s.staff in (0, 1)]
            if not bar_notes:
                continue

            avg_sp = 0.5 * (st0.sp + st1.sp)
            # Assign bar_notes to enclosing middle-gap beams; collect remaining ungrouped notes
            groups: list[list[Any]] = [[] for _ in bar_beams]
            ungrouped_notes: list[Any] = []
            for n in bar_notes:
                placed = False
                for gi, b in enumerate(bar_beams):
                    if (b.box[0] - 1.1 * avg_sp) <= n.cx <= (b.box[2] + 1.1 * avg_sp):
                        groups[gi].append(n)
                        placed = True
                        break
                if not placed:
                    ungrouped_notes.append(n)

            # Every middle-gap beam group must bridge both staves (staff 0 and staff 1)
            if any(
                not any(n.staff == 0 for n in g) or not any(n.staff == 1 for n in g)
                for g in groups
            ):
                continue

            # Reject if any rest falls inside a middle-gap beam's X span
            if any(
                any((b.box[0] - 0.8 * avg_sp) <= r.cx <= (b.box[2] + 0.8 * avg_sp) for b in bar_beams)
                for r in bar_rests
            ):
                continue

            beat_divs = (cur_div * 4) // eff_beat_type
            bar_divs = eff_beats * beat_divs
            if beat_divs <= 0 or (cur_div * 4) % eff_beat_type != 0:
                continue

            type_from_div = {
                cur_div * 2: "half",
                cur_div: "quarter",
                cur_div // 2: "eighth",
                cur_div // 4: "16th",
                cur_div // 8: "32nd",
            }
            beam_count_from_div = {cur_div // 2: 1, cur_div // 4: 2, cur_div // 8: 3}
            rest_dur_map = {
                "rest_whole": bar_divs,
                "rest_half": cur_div * 2,
                "rest_quarter": cur_div,
                "rest_eighth": cur_div // 2,
                "rest_16th": cur_div // 4,
                "rest_32nd": cur_div // 8,
            }

            # Cluster each beam group into chord columns by cx
            group_cols: list[tuple[float, list[list[Any]]]] = []
            valid_rhythm = True
            for bi_idx, g in enumerate(groups):
                g_sorted = sorted(g, key=lambda s: s.cx)
                cols: list[list[Any]] = []
                for s in g_sorted:
                    if cols and abs(s.cx - cols[-1][0].cx) <= 0.65 * avg_sp and s.staff == cols[-1][0].staff:
                        cols[-1].append(s)
                    else:
                        cols.append([s])
                if len(cols) not in (2, 4, 8) or beat_divs % len(cols) != 0:
                    valid_rhythm = False
                    break
                group_cols.append((bar_beams[bi_idx].box[0], cols))
            if not valid_rhythm:
                continue

            # Cluster ungrouped notes into chord columns and compute rest durations
            ungrouped_cols: list[list[Any]] = []
            for s in sorted(ungrouped_notes, key=lambda x: x.cx):
                if ungrouped_cols and abs(s.cx - ungrouped_cols[-1][0].cx) <= 0.65 * avg_sp and s.staff == ungrouped_cols[-1][0].staff:
                    ungrouped_cols[-1].append(s)
                else:
                    ungrouped_cols.append([s])

            rest_items: list[tuple[float, int, Any]] = []
            for r in bar_rests:
                rdur = rest_dur_map.get(r.cls)
                if not rdur or rdur not in type_from_div:
                    valid_rhythm = False
                    break
                rest_items.append((r.cx, rdur, r))
            if not valid_rhythm:
                continue

            rem_divs = bar_divs - len(group_cols) * beat_divs - sum(x[1] for x in rest_items)
            if ungrouped_cols:
                if rem_divs <= 0 or rem_divs % len(ungrouped_cols) != 0:
                    continue
                ug_dur = rem_divs // len(ungrouped_cols)
                if ug_dur not in type_from_div:
                    continue
            elif rem_divs != 0:
                continue

            # Build chronological timeline of chunks: ('beam', x, cols) | ('note', x, col, dur) | ('rest', x, rest_sym, dur)
            timeline: list[tuple[str, float, Any, int]] = []
            for bx, cols in group_cols:
                timeline.append(("beam", bx, cols, beat_divs))
            for col in ungrouped_cols:
                timeline.append(("note", col[0].cx, col, ug_dur))
            for rx, rdur, rsym in rest_items:
                timeline.append(("rest", rx, rsym, rdur))
            timeline.sort(key=lambda item: item[1])

            # Build pitch state & replace <note> elements cleanly
            bar_accids = [s for s in syms if s.bar == b_idx and s.fam == "accid"]
            meas_acc_state: dict[tuple[int, str, int], int] = {}

            def _make_note_el(s: Any, ni: int, dur: int, ntype: str, beam_val: str | None = None, nbeams: int = 0) -> ET.Element | None:
                st_obj = st0 if s.staff == 0 else st1
                staff_num = s.staff + 1
                sg, ln = cur_clefs.get(staff_num, ("G", 2))
                base_diat = _clef_base_diatonic(sg, ln)
                if base_diat is None:
                    return None
                pos: int | None = None
                raw_pos = s.attrs.get("staff_position")
                if raw_pos not in (None, "<na>"):
                    try:
                        p_int = int(raw_pos)
                        if abs(p_int) < 20 and float(s.attr_p.get("staff_position", 1.0)) >= 0.5:
                            pos = p_int
                    except ValueError:
                        pos = None
                if pos is None:
                    pos = int(round(((st_obj.y0 + st_obj.y1) / 2.0 - s.cy) / (st_obj.sp / 2.0)))

                diat = base_diat + 4 + pos
                octv, step_idx = divmod(diat, 7)
                step = _DIATONIC_STEPS[step_idx]

                explicit_acc: int | None = None
                best_ad = 1.6 * st_obj.sp
                for a in bar_accids:
                    if a.cls in accid_map and 0 < (s.cx - a.cx) <= 2.2 * st_obj.sp and abs(a.cy - s.cy) <= 0.8 * st_obj.sp:
                        d_a = abs(s.cx - a.cx) + abs(s.cy - a.cy)
                        if d_a < best_ad:
                            best_ad = d_a
                            explicit_acc = accid_map[a.cls]

                if explicit_acc is not None:
                    alter = explicit_acc
                    meas_acc_state[(staff_num, step, octv)] = alter
                else:
                    alter = meas_acc_state.get((staff_num, step, octv), _key_alter_for_step(step, cur_fifths))

                nel = ET.Element("note")
                if ni > 0:
                    ET.SubElement(nel, "chord")
                pel = ET.SubElement(nel, "pitch")
                ET.SubElement(pel, "step").text = step
                if alter != 0:
                    ET.SubElement(pel, "alter").text = str(alter)
                ET.SubElement(pel, "octave").text = str(octv)
                ET.SubElement(nel, "duration").text = str(dur)
                ET.SubElement(nel, "voice").text = "1"
                ET.SubElement(nel, "type").text = ntype
                if explicit_acc is not None and explicit_acc in accid_name:
                    ET.SubElement(nel, "accidental").text = accid_name[explicit_acc]
                ET.SubElement(nel, "staff").text = str(staff_num)
                if ni == 0 and beam_val is not None and nbeams > 0:
                    for bi in range(1, nbeams + 1):
                        ET.SubElement(nel, "beam", number=str(bi)).text = beam_val
                return nel

            new_notes: list[ET.Element] = []
            total_dur = 0
            for kind, _, payload, chunk_dur in timeline:
                if kind == "beam":
                    cols = payload
                    sub_dur = chunk_dur // len(cols)
                    ntype = type_from_div.get(sub_dur)
                    nbeams = beam_count_from_div.get(sub_dur, 0)
                    if not ntype:
                        valid_rhythm = False
                        break
                    for ci, col in enumerate(cols):
                        total_dur += sub_dur
                        bval = "begin" if ci == 0 else ("end" if ci == len(cols) - 1 else "continue")
                        for ni, s in enumerate(sorted(col, key=lambda x: x.cy, reverse=True)):
                            nel = _make_note_el(s, ni, sub_dur, ntype, beam_val=bval, nbeams=nbeams)
                            if nel is None:
                                valid_rhythm = False
                                break
                            new_notes.append(nel)
                        if not valid_rhythm:
                            break
                elif kind == "note":
                    col = payload
                    ntype = type_from_div.get(chunk_dur)
                    if not ntype:
                        valid_rhythm = False
                        break
                    total_dur += chunk_dur
                    for ni, s in enumerate(sorted(col, key=lambda x: x.cy, reverse=True)):
                        nel = _make_note_el(s, ni, chunk_dur, ntype)
                        if nel is None:
                            valid_rhythm = False
                            break
                        new_notes.append(nel)
                else:  # rest
                    rsym = payload
                    ntype = type_from_div.get(chunk_dur)
                    if not ntype:
                        valid_rhythm = False
                        break
                    total_dur += chunk_dur
                    nel = ET.Element("note")
                    ET.SubElement(nel, "rest")
                    ET.SubElement(nel, "duration").text = str(chunk_dur)
                    ET.SubElement(nel, "voice").text = "1"
                    ET.SubElement(nel, "type").text = ntype
                    ET.SubElement(nel, "staff").text = str((rsym.staff if rsym.staff in (0, 1) else 0) + 1)
                    new_notes.append(nel)
                if not valid_rhythm:
                    break

            if not valid_rhythm or total_dur != bar_divs or not new_notes:
                continue

            # Replace only musical payload (<note>, <backup>, <forward>); keep <attributes>, <direction>, <barline>
            kept_prefix = [c for c in list(meas) if c.tag in ("attributes", "direction", "print")]
            kept_suffix = [c for c in list(meas) if c.tag == "barline"]
            for c in list(meas):
                meas.remove(c)
            for c in kept_prefix:
                meas.append(c)
            for c in new_notes:
                meas.append(c)
            for c in kept_suffix:
                meas.append(c)
            changed = True

        if not changed:
            return xml_str
        ET.indent(root, space="  ")
        return ET.tostring(root, encoding="unicode")
    except Exception:
        return xml_str


def rescan_single_staff_strip(
    png_path: Path,
    page_xml_path: Path,
    opts: CopistaOptions,
    page_no: int,
    sys_idx: int,
    page_part_idx: int,
    staff_no_in_part: int,
    work_dir: Path,
    is_grand_staff: bool = False,
    page_part_idx_2: int | None = None,
    expected_time_sigs: dict[int, tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Crop one staff (or grand-staff pair with split-line isolation) and re-run copisteria OMR."""
    from copisteria import front, pipeline as cop_pipe, write
    from copisteria.revise import read_revised

    _install_staff_dedup()
    _install_systems_staff_rescue()
    _install_assign_guard()
    _install_chord_merge_guard()
    _apply_copisteria_env(opts)
    global _ENABLE_STAFF_DEDUP, _ACTIVE_PERC_EXCLUDE_Y, _ACTIVE_SPLIT_LINES, _ACTIVE_MEASURE_BOXES
    _ENABLE_STAFF_DEDUP = bool(opts.merge_overlapping_staves)

    model = _get_evidence_model()
    im = Image.open(png_path).convert("L")
    saved_sts = _load_page_layout_staves(
        page_xml_path,
        sys_idx,
        page_part_idx,
        staff_no_in_part,
        is_grand_staff=is_grand_staff,
        page_part_idx_2=page_part_idx_2,
    )
    if saved_sts is not None:
        st, st2 = saved_sts
    else:
        dets, cands, _ = cop_pipe.inputs(png_path, model)
        raw_pbands = opts.percussion_bands.get(page_no) or opts.percussion_bands.get(str(page_no)) or []
        _ACTIVE_PERC_EXCLUDE_Y = [
            (float(b["y0"]) * im.height, float(b["y1"]) * im.height)
            for b in raw_pbands
        ]
        try:
            lay = front.build(dets, im.width, im.height, image=im, cands=cands)
        finally:
            _ACTIVE_PERC_EXCLUDE_Y = []

        if not lay.systems or not lay.staves:
            raise RuntimeError("未能识别该页的谱表版面")

        systems_sorted = sorted(lay.systems, key=lambda sy: lay.staves[sy.staves[0]].y0)
        sys_obj = systems_sorted[min(max(0, sys_idx), len(systems_sorted) - 1)]
        part_entries = _build_sys_part_entries(lay, sys_obj, dets, im.height, opts, page_no)

        st2 = None
        if part_entries and 0 <= page_part_idx < len(part_entries):
            sts1 = part_entries[page_part_idx][1]
            if is_grand_staff:
                st = sts1[0]
                if page_part_idx_2 is not None and 0 <= page_part_idx_2 < len(part_entries):
                    sts2 = part_entries[page_part_idx_2][1]
                    st2 = sts2[-1]
                elif len(sts1) >= 2:
                    st2 = sts1[-1]
            else:
                st = sts1[min(max(0, staff_no_in_part - 1), len(sts1) - 1)]
        else:
            sys_sts = sorted([lay.staves[i] for i in sys_obj.staves], key=lambda s: s.y0)
            st = sys_sts[min(max(0, page_part_idx), len(sys_sts) - 1)]

    if is_grand_staff and st2 is not None and st2.y0 > st.y0:
        top_st, bot_st = st, st2
        cy0 = max(0, int(round(top_st.y0 - 4.8 * top_st.sp)))
        cy1 = min(im.height, int(round(bot_st.y1 + 4.5 * bot_st.sp)))
        # Prefer user's split line between top_st and bot_st if present, else use midpoint
        orig_split_y = 0.5 * (top_st.y1 + bot_st.y0)
        raw_lines = opts.split_lines.get(page_no) or opts.split_lines.get(str(page_no)) or []
        for ln in raw_lines:
            ly = float(ln["y"]) * im.height
            if top_st.y1 - top_st.sp <= ly <= bot_st.y0 + bot_st.sp:
                orig_split_y = ly
                break
        grand_mode = True
    else:
        cy0 = max(0, int(round(st.y0 - 4.8 * st.sp)))
        cy1 = min(im.height, int(round(st.y1 + 4.5 * st.sp)))
        orig_split_y = None
        grand_mode = False

    strip = im.crop((0, cy0, im.width, cy1))

    canvas_h = max(800, strip.height + 500)
    canvas = Image.new("L", (im.width, canvas_h), 255)
    paste_y = (canvas_h - strip.height) // 2
    canvas.paste(strip, (0, paste_y))

    import uuid

    work_dir.mkdir(parents=True, exist_ok=True)
    tag = "grand" if grand_mode else f"s{staff_no_in_part}"
    strip_file = f"rescan_strip_p{page_no:03d}_sys{sys_idx+1}_part{page_part_idx+1}_{tag}.png"
    strip.save(work_dir / strip_file, format="PNG")
    tmp_stem = f"_rescan_p{page_no:03d}_sys{sys_idx+1}_part{page_part_idx+1}_{tag}_{uuid.uuid4().hex[:6]}"
    tmp_path = work_dir / f"{tmp_stem}.png"
    canvas.save(tmp_path)

    if grand_mode and orig_split_y is not None:
        canvas_split_y = float(paste_y + (orig_split_y - cy0))
        _ACTIVE_SPLIT_LINES = [(0.0, float(canvas.width), canvas_split_y)]
    else:
        _ACTIVE_SPLIT_LINES = []
    _ACTIVE_MEASURE_BOXES = _load_page_layout_measure_boxes(page_xml_path, sys_idx) or []

    try:
        s_dets, s_cands, s_feats = cop_pipe.inputs(tmp_path, model)
        rd = read_revised(
            s_dets,
            canvas.width,
            canvas.height,
            model,
            device="cpu",
            attention=False,
            image=canvas,
            cands=s_cands,
            feats=s_feats,
        )
        xml_str = write.write(rd, texts=None, image=canvas)
        if grand_mode:
            xml_str = _rebuild_cross_staff_beaming_measures(
                xml_str,
                rd,
                expected_time_sigs=expected_time_sigs,
            )
    finally:
        _ACTIVE_SPLIT_LINES = []
        _ACTIVE_MEASURE_BOXES = []
        for leftover in work_dir.glob(f"{tmp_stem}*"):
            leftover.unlink(missing_ok=True)

    return {
        "strip_xml": xml_str,
        "strip_file": strip_file,
        "page_no": page_no,
        "sys_idx": sys_idx + 1,
        "is_grand": grand_mode,
    }


def _scale_elem_durations(elem: Any, src_div: int, dst_div: int) -> None:
    if src_div <= 0 or dst_div <= 0 or src_div == dst_div:
        return
    for dur in elem.findall(".//duration"):
        if dur.text and dur.text.strip().isdigit():
            val = int(dur.text.strip())
            dur.text = str(max(1, int(round(val * dst_div / src_div))))


_DIATONIC_STEPS = ["C", "D", "E", "F", "G", "A", "B"]


def _clef_base_diatonic(sign: str, line: int) -> int | None:
    """Return diatonic index of the bottom staff line (staff line 1) for G/F/C clefs."""
    s = (sign or "").upper()
    if s == "G":
        return (4 * 7 + 4) - (line - 1) * 2
    if s == "F":
        return (3 * 7 + 3) - (line - 1) * 2
    if s == "C":
        return (4 * 7 + 0) - (line - 1) * 2
    return None


def _measure_explicit_clef(measure_el: Any, target_staff: int = 1) -> tuple[str, int] | None:
    clef: tuple[str, int] | None = None
    for attr in measure_el.findall("attributes"):
        clefs = attr.findall("clef")
        for cl in clefs:
            num = int((cl.get("number") or "1").strip() or "1")
            if num != target_staff and len(clefs) > 1:
                continue
            if cl.get("number") and num != target_staff:
                continue
            sign = (cl.findtext("sign") or "").strip().upper()
            line_txt = (cl.findtext("line") or "").strip()
            if sign in ("G", "F", "C"):
                line = int(line_txt) if line_txt.isdigit() else (2 if sign == "G" else (4 if sign == "F" else 3))
                clef = (sign, line)
    return clef


def _measure_effective_clef(part_el: Any, upto_idx: int, target_staff: int = 1) -> tuple[str, int] | None:
    clef: tuple[str, int] | None = None
    measures = part_el.findall("measure")
    for i in range(min(upto_idx + 1, len(measures))):
        explicit = _measure_explicit_clef(measures[i], target_staff)
        if explicit is not None:
            clef = explicit
    return clef


def _shift_events_clef_diatonic(events: list[Any], diatonic_shift: int) -> None:
    if diatonic_shift == 0:
        return
    for ev in events:
        if ev.tag != "note":
            continue
        pitch = ev.find("pitch")
        if pitch is None:
            continue
        step_el = pitch.find("step")
        oct_el = pitch.find("octave")
        if step_el is None or oct_el is None or not step_el.text or not oct_el.text:
            continue
        step = step_el.text.strip().upper()
        if step not in _DIATONIC_STEPS or not oct_el.text.strip().lstrip("-").isdigit():
            continue
        idx = int(oct_el.text.strip()) * 7 + _DIATONIC_STEPS.index(step) + diatonic_shift
        new_oct, new_s = divmod(idx, 7)
        step_el.text = _DIATONIC_STEPS[new_s]
        oct_el.text = str(new_oct)


def _measure_effective_div(part_el: Any, upto_idx: int) -> int:
    div = 1
    measures = part_el.findall("measure")
    for i in range(min(upto_idx + 1, len(measures))):
        attr = measures[i].find("attributes")
        if attr is not None:
            d_el = attr.find("divisions")
            if d_el is not None and d_el.text and d_el.text.strip().isdigit():
                div = max(1, int(d_el.text.strip()))
    return div


def _measure_staff_total_dur(children: list[Any], target_staff: int) -> int:
    cur = 0
    max_cur = 0
    for ch in children:
        if ch.tag == "backup":
            d_el = ch.find("duration")
            if d_el is not None and d_el.text and d_el.text.strip().isdigit():
                cur = max(0, cur - int(d_el.text.strip()))
            continue
        if ch.tag not in ("note", "forward"):
            continue
        if ch.tag == "note" and ch.find("chord") is not None:
            continue
        st_el = ch.find("staff")
        st_val = int(st_el.text.strip()) if (st_el is not None and st_el.text and st_el.text.strip().isdigit()) else 1
        if st_val != target_staff:
            continue
        d_el = ch.find("duration")
        if d_el is not None and d_el.text and d_el.text.strip().isdigit():
            cur += int(d_el.text.strip())
            max_cur = max(max_cur, cur)
    return max_cur


def _filter_staff_events_with_backup(events: list[Any], target_staff: int) -> list[Any]:
    """Filter note/forward/backup events for target_staff while preserving intra-staff backups."""
    segs: list[list[Any]] = [[]]
    for ch in events:
        if ch.tag == "backup":
            segs.append([])
        elif ch.tag in ("note", "forward"):
            st_el = ch.find("staff")
            st_val = int(st_el.text.strip()) if (st_el is not None and st_el.text and st_el.text.strip().isdigit()) else 1
            if st_val == target_staff:
                segs[-1].append(ch)
    kept_segs = [s for s in segs if s]
    out: list[Any] = []
    for idx, seg in enumerate(kept_segs):
        if idx > 0:
            prev_dur = _measure_staff_total_dur(kept_segs[idx - 1], target_staff)
            if prev_dur > 0:
                bk = ET.Element("backup")
                ET.SubElement(bk, "duration").text = str(prev_dur)
                out.append(bk)
        out.extend(seg)
    return out


def _strip_stale_clefs_from_elems(elems: list[Any], n_staves: int, target_staff: int) -> list[Any]:
    cleaned: list[Any] = []
    for ch in elems:
        if ch.tag == "attributes":
            for cl in list(ch.findall("clef")):
                num = int((cl.get("number") or "1").strip() or "1")
                if n_staves < 2 or not cl.get("number") or num == target_staff:
                    ch.remove(cl)
            if len(list(ch)) > 0:
                cleaned.append(ch)
        else:
            cleaned.append(ch)
    return cleaned


def _merge_complementary_split_voices(events: list[Any]) -> list[Any]:
    """Merge 3-layer single-staff split: [whole] + two time-disjoint complementary layers summing to bar_divs."""
    segs: list[list[Any]] = [[]]
    for ev in events:
        if ev.tag == "backup":
            segs.append([])
        else:
            segs[-1].append(ev)
    if len(segs) != 3:
        return events

    def _ev_dur(ev: Any) -> int:
        if ev.tag == "note" and ev.find("chord") is not None:
            return 0
        d = ev.findtext("duration")
        return int(d.strip()) if (d and d.strip().isdigit()) else 0

    seg0, seg1, seg2 = segs
    # seg0: single full-bar note (or chord)
    if not seg0 or any(e.tag != "note" or e.find("rest") is not None for e in seg0):
        return events
    if not all(e.find("chord") is not None for e in seg0[1:]):
        return events
    bar_divs = _ev_dur(seg0[0])
    if bar_divs <= 0:
        return events

    def _collect_spans(seg: list[Any]) -> tuple[list[tuple[int, int, list[Any]]], list[tuple[int, int, list[Any]]]] | None:
        notes: list[tuple[int, int, list[Any]]] = []
        rests: list[tuple[int, int, list[Any]]] = []
        t = 0
        for e in seg:
            if e.tag == "forward":
                d = _ev_dur(e)
                if d < 0:
                    return None
                t += d
            elif e.tag == "note":
                if e.find("chord") is not None:
                    if not notes:
                        return None
                    notes[-1][2].append(e)
                    continue
                d = _ev_dur(e)
                if d <= 0:
                    return None
                if e.find("rest") is None:
                    notes.append((t, t + d, [e]))
                else:
                    rests.append((t, t + d, [e]))
                t += d
            else:
                return None
        return (notes, rests) if 0 < t <= bar_divs else None

    c1 = _collect_spans(seg1)
    c2 = _collect_spans(seg2)
    if not c1 or not c2:
        return events
    n1, r1 = c1
    n2, r2 = c2
    if not n1 or not n2:
        return events

    # Note spans across seg1 and seg2 must be strictly time-disjoint
    for s1, e1, _ in n1:
        for s2, e2, _ in n2:
            if max(s1, s2) < min(e1, e2):
                return events

    all_notes = n1 + n2
    kept_rests: list[tuple[int, int, list[Any]]] = []
    seen_rest_windows: set[tuple[int, int]] = set()
    for rs, re, grp in r1 + r2:
        if any(max(rs, ns) < min(re, ne) for ns, ne, _ in all_notes):
            continue
        if (rs, re) in seen_rest_windows:
            continue
        seen_rest_windows.add((rs, re))
        kept_rests.append((rs, re, grp))

    all_spans = sorted(all_notes + kept_rests, key=lambda x: x[0])
    # Must tile [0, bar_divs] contiguously with zero gaps and zero overlaps
    cur_t = 0
    merged_v2: list[Any] = []
    for s_t, e_t, grp in all_spans:
        if s_t != cur_t:
            return events
        cur_t = e_t
        merged_v2.extend(grp)
    if cur_t != bar_divs:
        return events

    for e in seg0:
        v = e.find("voice")
        if v is None:
            v = ET.SubElement(e, "voice")
        v.text = "1"
    for e in merged_v2:
        v = e.find("voice")
        if v is None:
            v = ET.SubElement(e, "voice")
        v.text = "2"

    bk = ET.Element("backup")
    ET.SubElement(bk, "duration").text = str(bar_divs)
    return seg0 + [bk] + merged_v2


def patch_merged_measures_from_strip(
    merged_xml_path: Path,
    strip_xml_str: str,
    part_id: str,
    staff_no: int,
    measure_pairs: list[tuple[Any, ...]],
    expected_sys_measures: int,
) -> tuple[list[int], list[str]]:
    """Patch specific measures in merged_xml_path using strip_xml_str (supports 1-staff and 2-staff grand staves)."""
    import copy
    import xml.etree.ElementTree as ET

    src_root = ET.fromstring(strip_xml_str)
    src_parts = src_root.findall("part")
    if not src_parts:
        return ([], ["单行重扫未识别出有效声部"])
    src_part_0 = src_parts[0]
    src_measures_0 = src_part_0.findall("measure")
    if len(src_measures_0) != expected_sys_measures:
        return (
            [],
            [f"重扫得到 {len(src_measures_0)} 小节，与原系统 {expected_sys_measures} 小节不一致，为避免错拍未自动覆盖"],
        )

    dst_tree = ET.parse(merged_xml_path)
    dst_root = dst_tree.getroot()
    dst_part = None
    for p in dst_root.findall("part"):
        if p.get("id") == part_id:
            dst_part = p
            break
    if dst_part is None:
        return ([], [f"在 merged.musicxml 中未找到声部 {part_id}"])

    dst_measures = dst_part.findall("measure")
    n_staves = 1
    for m in dst_measures[:3]:
        attr = m.find("attributes")
        if attr is not None:
            st_el = attr.find("staves")
            if st_el is not None and st_el.text and st_el.text.strip().isdigit():
                n_staves = max(n_staves, int(st_el.text.strip()))

    updated: list[int] = []
    skipped: list[str] = []
    cross_staff_patched: set[int] = set()

    for pair in sorted(measure_pairs, key=lambda p: (int(p[0]), int(p[2]) if len(p) >= 3 else staff_no)):
        g_m_idx = int(pair[0])
        m_in_sys = int(pair[1])
        target_staff = int(pair[2]) if len(pair) >= 3 else staff_no
        d_i = g_m_idx - 1
        s_i = m_in_sys - 1
        if d_i in cross_staff_patched:
            continue
        if not (0 <= d_i < len(dst_measures)) or not (0 <= s_i < len(src_measures_0)):
            skipped.append(f"第 {g_m_idx} 小节索引越界")
            continue

        dst_m = dst_measures[d_i]
        dst_div = _measure_effective_div(dst_part, d_i)
        # Use previous measure's effective clef when d_i > 0 so a stale wrong <clef> on dst_m doesn't poison calibration
        dst_clef = _measure_effective_clef(dst_part, d_i - 1 if d_i > 0 else 0, target_staff)

        is_cross_staff_voice = False
        # Pick source part & filter by staff if grand-staff rescan produced 2 separate parts or 1 combined 2-staff part
        if len(src_parts) >= 2 and 1 <= target_staff <= len(src_parts):
            chosen_src_part = src_parts[target_staff - 1]
            src_measures_list = chosen_src_part.findall("measure")
            if s_i >= len(src_measures_list):
                skipped.append(f"第 {g_m_idx} 小节在重扫第 {target_staff} 行缺失")
                continue
            src_m = copy.deepcopy(src_measures_list[s_i])
            src_div = _measure_effective_div(chosen_src_part, s_i)
            src_clef = _measure_effective_clef(chosen_src_part, s_i, 1)
            src_has_explicit_mid_clef = s_i > 0 and src_m.find("attributes/clef") is not None
            _scale_elem_durations(src_m, src_div, dst_div)
            new_events = [copy.deepcopy(ch) for ch in list(src_m) if ch.tag in ("note", "backup", "forward")]
        else:
            src_m = copy.deepcopy(src_measures_0[s_i])
            src_div = _measure_effective_div(src_part_0, s_i)
            src_clef = _measure_effective_clef(src_part_0, s_i, target_staff if n_staves >= 2 else 1)
            src_has_explicit_mid_clef = s_i > 0 and src_m.find("attributes/clef") is not None
            _scale_elem_durations(src_m, src_div, dst_div)
            all_ev = [copy.deepcopy(ch) for ch in list(src_m) if ch.tag in ("note", "backup", "forward")]
            if (
                n_staves >= 2
                and src_m.find("backup") is None
                and {ev.findtext("staff") for ev in all_ev if ev.tag == "note"} == {"1", "2"}
            ):
                is_cross_staff_voice = True
                new_events = all_ev
            elif n_staves >= 2 and any(ev.find("staff") is not None for ev in all_ev):
                new_events = _filter_staff_events_with_backup(all_ev, target_staff)
            else:
                new_events = all_ev

        dst_explicit_clef = _measure_explicit_clef(dst_m, target_staff) if (d_i > 0 and s_i == 0) else None
        keep_page_clef = bool(dst_explicit_clef and src_clef and dst_explicit_clef == src_clef)

        if is_cross_staff_voice:
            for st_num in (1, 2):
                dc = _measure_effective_clef(dst_part, d_i - 1 if d_i > 0 else 0, st_num)
                sc = _measure_effective_clef(src_part_0, s_i, st_num)
                if dc and sc and dc != sc:
                    db = _clef_base_diatonic(*dc)
                    sb = _clef_base_diatonic(*sc)
                    if db is not None and sb is not None:
                        st_evs = [ev for ev in new_events if (ev.findtext("staff") or "1") == str(st_num)]
                        _shift_events_clef_diatonic(st_evs, db - sb)
        elif not src_has_explicit_mid_clef and not keep_page_clef and dst_clef and src_clef and dst_clef != src_clef:
            d_base = _clef_base_diatonic(*dst_clef)
            s_base = _clef_base_diatonic(*src_clef)
            if d_base is not None and s_base is not None:
                _shift_events_clef_diatonic(new_events, d_base - s_base)

        if not new_events:
            skipped.append(f"第 {g_m_idx} 小节重扫结果为空")
            continue

        preserved_head: list[Any] = []
        preserved_tail: list[Any] = []
        old_events: list[Any] = []
        seen_event = False
        for ch in list(dst_m):
            if ch.tag in ("note", "backup", "forward"):
                seen_event = True
                old_events.append(ch)
            elif not seen_event:
                preserved_head.append(ch)
            else:
                preserved_tail.append(ch)

        # Strip stale mid-piece <clef> on dst_m (both head and tail) when rescan did not detect an actual clef change here
        if not is_cross_staff_voice and d_i > 0 and not src_has_explicit_mid_clef and not keep_page_clef:
            preserved_head = _strip_stale_clefs_from_elems(preserved_head, n_staves, target_staff)
            preserved_tail = _strip_stale_clefs_from_elems(preserved_tail, n_staves, target_staff)

        if is_cross_staff_voice:
            final_events = new_events
            cross_staff_patched.add(d_i)
        elif n_staves >= 2:
            other_staff = 2 if target_staff == 1 else 1
            other_events = _filter_staff_events_with_backup(old_events, other_staff)

            for ev in new_events:
                if ev.tag == "backup":
                    continue
                st_el = ev.find("staff")
                if st_el is None:
                    st_el = ET.SubElement(ev, "staff")
                st_el.text = str(target_staff)
                v_el = ev.find("voice")
                if v_el is None:
                    v_el = ET.SubElement(ev, "voice")
                raw_v = int(v_el.text.strip()) if (v_el.text and v_el.text.strip().isdigit()) else 1
                if target_staff == 1:
                    v_el.text = str(((raw_v - 1) % 4) + 1)
                else:
                    v_el.text = str(((raw_v - 1) % 4) + 5)

            s1_events = new_events if target_staff == 1 else other_events
            s2_events = other_events if target_staff == 1 else new_events
            s1_dur = _measure_staff_total_dur(s1_events, 1)

            combined: list[Any] = []
            combined.extend(s1_events)
            if s1_dur > 0 and s2_events:
                bk = ET.Element("backup")
                d_el = ET.SubElement(bk, "duration")
                d_el.text = str(s1_dur)
                combined.append(bk)
            combined.extend(s2_events)
            final_events = combined
        else:
            for ev in new_events:
                st_el = ev.find("staff")
                if st_el is not None:
                    ev.remove(st_el)
            final_events = _merge_complementary_split_voices(new_events)

        for ch in list(dst_m):
            dst_m.remove(ch)
        for ch in preserved_head:
            dst_m.append(ch)
        for ch in final_events:
            dst_m.append(ch)
        for ch in preserved_tail:
            dst_m.append(ch)

        updated.append(g_m_idx)

    if updated:
        from app.step4_omr.schema import safe_replace, unique_tmp_path

        tmp_out = unique_tmp_path(merged_xml_path)
        dst_tree.write(tmp_out, encoding="utf-8", xml_declaration=True)
        safe_replace(tmp_out, merged_xml_path)
    return (updated, skipped)
