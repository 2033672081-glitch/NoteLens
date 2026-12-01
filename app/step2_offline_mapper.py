"""Pure-local offline per-page instrument mapper & cross-page stitching engine (0 API calls)."""
from __future__ import annotations

import math
import re
import time
from pathlib import Path
from typing import Any


_GENERIC_NAME_RE = re.compile(
    r"^(?:instrument\s*\d+|staff\s*\d+|track\s*\d+|part\s*\d+|unknown|未命名|未知乐器|声部\s*\d*)$",
    re.IGNORECASE,
)


def _is_generic_instrument(name: str) -> bool:
    s = str(name or "").strip()
    return (not s) or bool(_GENERIC_NAME_RE.match(s))


def _norm_token(s: str) -> str:
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", str(s or "").lower())


def _compute_system_ynorms(staves: list[dict[str, Any]]) -> dict[int, float]:
    """Compute normalized vertical center y_norm in [0.0, 1.0] within each system."""
    by_sys: dict[int, list[dict[str, Any]]] = {}
    for st in staves:
        if st.get("status") in ("false_positive", "ossia_or_cue"):
            continue
        sidx = int(st.get("system_idx") or 1)
        by_sys.setdefault(sidx, []).append(st)

    ynorms: dict[int, float] = {}
    for _sidx, items in by_sys.items():
        if not items:
            continue
        centers = [
            (int(st.get("staff_id") or 0), 0.5 * (float(st.get("y0") or 0.0) + float(st.get("y1") or 0.0)))
            for st in items
        ]
        y_min = min(c for _, c in centers)
        y_max = max(c for _, c in centers)
        span = max(1.0, y_max - y_min)
        n = len(centers)
        for idx, (sid, cy) in enumerate(sorted(centers, key=lambda t: t[1])):
            if n == 1:
                ynorms[sid] = 0.5
            else:
                ynorms[sid] = round(max(0.0, min(1.0, (cy - y_min) / span)), 4)
    return ynorms


def _diagnose_staff_match(st: dict[str, Any]) -> tuple[str, str]:
    """Return (match_source, match_note) explaining how local engine assigned this row."""
    if st.get("status") == "false_positive":
        return "ignored", "已标记忽略"
    if st.get("offline_manual_locked") or st.get("match_source") == "manual":
        return "manual", "手动锁定"
    canon = str(st.get("canonical_instrument") or "").strip()
    raw_lbl = str(st.get("raw_label") or "").strip()
    if _is_generic_instrument(canon):
        if raw_lbl:
            return "fallback_generic", f"OCR 原文「{raw_lbl}」未能匹配乐器库，建议手动选择"
        return "fallback_generic", "左侧无乐器标签，按兜底编号占位"
    if st.get("match_source") in ("y0_stitch", "same_count"):
        return str(st.get("match_source")), str(st.get("match_note") or "按模板页跨页拼接")
    if raw_lbl and not st.get("label_missing_or_clipped"):
        return "ocr", f"左侧 OCR「{raw_lbl}」命中"
    return "inherited", "沿用上页或系统纵坐标推断"


def build_offline_mapper_payload(roster: dict[str, Any]) -> dict[str, Any]:
    """Build structured per-page / per-row mapping data with local engine diagnostics."""
    pages_out: list[dict[str, Any]] = []
    best_tpl_page = 0
    best_tpl_score = (-1, -1)

    for pg in sorted(roster.get("pages") or [], key=lambda p: int(p.get("page_no") or 0)):
        if pg.get("excluded"):
            continue
        pno = int(pg.get("page_no") or 0)
        staves = list(pg.get("resolved_staves") or [])
        ynorms = _compute_system_ynorms(staves)
        rows: list[dict[str, Any]] = []
        ok_cnt = 0
        named_cnt = 0
        for st in sorted(staves, key=lambda s: int(s.get("staff_id") or 0)):
            sid = int(st.get("staff_id") or 0)
            canon = str(st.get("canonical_instrument") or "").strip()
            players = [str(x).strip() for x in (st.get("players") or []) if str(x).strip()]
            if not players and canon:
                players = [canon]
            msrc, mnote = _diagnose_staff_match(st)
            status = str(st.get("status") or "ok")
            if status not in ("false_positive", "ossia_or_cue"):
                ok_cnt += 1
                if not _is_generic_instrument(canon):
                    named_cnt += 1
            rows.append(
                {
                    "staff_id": sid,
                    "system_idx": int(st.get("system_idx") or 1),
                    "raw_label": str(st.get("raw_label") or ""),
                    "canonical_instrument": canon,
                    "players": players,
                    "display_name": " / ".join(players) if players else canon,
                    "transposition_key": str(st.get("user_transposition_key") or st.get("transposition_key") or "C"),
                    "staff_type": str(st.get("staff_type") or "5-line"),
                    "grand_staff_group": st.get("grand_staff_group"),
                    "status": status,
                    "track_ids": list(st.get("track_ids") or []),
                    "y_norm": ynorms.get(sid, 0.5),
                    "match_source": msrc,
                    "match_note": mnote,
                }
            )
        # Prefer fullest page with highest named-instrument count as default stitching template
        sys1_cnt = sum(1 for r in rows if r["system_idx"] == 1 and r["status"] not in ("false_positive", "ossia_or_cue"))
        sc = (sys1_cnt, named_cnt)
        if sc > best_tpl_score:
            best_tpl_score = sc
            best_tpl_page = pno
        pages_out.append(
            {
                "page_no": pno,
                "active_staff_count": ok_cnt,
                "named_count": named_cnt,
                "fallback_count": sum(1 for r in rows if r["match_source"] == "fallback_generic"),
                "staves": rows,
            }
        )

    return {
        "run_mode": str(roster.get("run_mode") or ""),
        "revision": int(roster.get("revision") or 1),
        "recommended_template_page": best_tpl_page or (pages_out[0]["page_no"] if pages_out else 0),
        "tracks": list(roster.get("tracks") or []),
        "pages": pages_out,
    }


def _ocr_matches_template(row: dict[str, Any], tmpl: dict[str, Any]) -> bool:
    """Check if row's OCR label or recognized canonical name matches template track."""
    r_canon = str(row.get("canonical_instrument") or "").strip()
    t_canon = str(tmpl.get("canonical_instrument") or "").strip()
    if not _is_generic_instrument(r_canon) and not _is_generic_instrument(t_canon):
        if _norm_token(r_canon) == _norm_token(t_canon):
            return True
    raw = _norm_token(row.get("raw_label") or "")
    if len(raw) >= 2:
        t_tok = _norm_token(t_canon)
        if t_tok and (raw in t_tok or t_tok.startswith(raw[:3])):
            return True
    return False


def _monotonic_dp_match(
    rows: list[dict[str, Any]],
    template: list[dict[str, Any]],
) -> list[tuple[int, int, str]]:
    """Order-preserving DP matching K rows -> M template slots (K <= M).
    Minimizes normalized y0 distance + rank prior - OCR anchor bonus - grand-staff continuity."""
    K = len(rows)
    M = len(template)
    if K == 0 or M == 0:
        return []
    if K == M:
        return [(i, i, "same_count") for i in range(K)]

    INF = 1e9
    dp = [[INF] * M for _ in range(K)]
    parent = [[-1] * M for _ in range(K)]

    def _pair_cost(i: int, j: int) -> float:
        r = rows[i]
        t = template[j]
        ry = float(r.get("y_norm", i / max(1, K - 1)))
        ty = float(t.get("y_norm", j / max(1, M - 1)))
        r_rank = i / max(1, K - 1) if K > 1 else 0.5
        t_rank = j / max(1, M - 1) if M > 1 else 0.5
        cost = abs(ry - ty) * 1.0 + abs(r_rank - t_rank) * 0.28
        if _ocr_matches_template(r, t):
            cost -= 0.85
        return cost

    for j in range(M - K + 1):
        dp[0][j] = _pair_cost(0, j)

    for i in range(1, K):
        for j in range(i, M - (K - 1 - i)):
            base = _pair_cost(i, j)
            best_prev = INF
            best_p = -1
            for pj in range(i - 1, j):
                c = dp[i - 1][pj] + base
                # Reward keeping grand-staff pairs adjacent if both rows & templates share a group
                rg_cur = rows[i].get("grand_staff_group")
                rg_prev = rows[i - 1].get("grand_staff_group")
                tg_cur = template[j].get("grand_staff_group")
                tg_prev = template[pj].get("grand_staff_group")
                if rg_cur and rg_cur == rg_prev and tg_cur and tg_cur == tg_prev and j == pj + 1:
                    c -= 0.22
                if c < best_prev:
                    best_prev = c
                    best_p = pj
            dp[i][j] = best_prev
            parent[i][j] = best_p

    end_j = min(range(K - 1, M), key=lambda j: dp[K - 1][j])
    pairs: list[tuple[int, int]] = []
    cur_j = end_j
    for i in range(K - 1, -1, -1):
        pairs.append((i, cur_j))
        cur_j = parent[i][cur_j]
    pairs.reverse()

    out: list[tuple[int, int, str]] = []
    for i, j in pairs:
        src = "ocr" if _ocr_matches_template(rows[i], template[j]) else "y0_stitch"
        out.append((i, j, src))
    return out


def compute_local_cross_page_stitch(
    roster: dict[str, Any],
    *,
    template_page_no: int,
    template_staves: list[dict[str, Any]] | None = None,
    mode: str = "ynorm_smart",
    scope: str = "all",
) -> dict[str, Any]:
    """Compute proposed cross-page staff-to-track stitching using local geometry + OCR."""
    payload = build_offline_mapper_payload(roster)
    pages_by_no = {int(p["page_no"]): p for p in payload["pages"]}
    tpl_pg = pages_by_no.get(int(template_page_no))
    if not tpl_pg:
        raise ValueError(f"找不到模板页 P{template_page_no}")

    # Merge optional unsaved user edits from the template page
    tpl_rows = [dict(r) for r in tpl_pg["staves"]]
    if template_staves:
        by_sid = {int(x.get("staff_id") or 0): x for x in template_staves}
        for r in tpl_rows:
            ed = by_sid.get(int(r["staff_id"]))
            if not ed:
                continue
            for k in ("canonical_instrument", "players", "transposition_key", "grand_staff_group", "staff_type", "status"):
                if k in ed:
                    r[k] = ed[k]

    # Use system 1 of the template page as the canonical top-to-bottom instrument template
    tpl_sys1 = [
        r for r in tpl_rows
        if int(r.get("system_idx") or 1) == 1 and r.get("status") not in ("false_positive", "ossia_or_cue")
    ]
    if not tpl_sys1:
        tpl_sys1 = [r for r in tpl_rows if r.get("status") not in ("false_positive", "ossia_or_cue")]
    if not tpl_sys1:
        raise ValueError("模板页没有有效谱行可供拼接")

    # Re-normalize template y_norm cleanly across tpl_sys1
    M = len(tpl_sys1)
    for idx, t in enumerate(tpl_sys1):
        if "y_norm" not in t or t["y_norm"] is None:
            t["y_norm"] = round(idx / max(1, M - 1), 4) if M > 1 else 0.5

    stitched_pages: dict[int, list[dict[str, Any]]] = {}
    updated_pages: list[int] = []
    total_rows = 0

    for pno, pg in sorted(pages_by_no.items()):
        if pno == int(template_page_no):
            continue
        if scope == "downstream" and pno < int(template_page_no):
            continue

        by_sys: dict[int, list[dict[str, Any]]] = {}
        for r in pg["staves"]:
            if r.get("status") in ("false_positive", "ossia_or_cue"):
                continue
            by_sys.setdefault(int(r.get("system_idx") or 1), []).append(r)

        page_proposals: list[dict[str, Any]] = []
        for sidx, s_rows in sorted(by_sys.items()):
            K = len(s_rows)
            if K == 0:
                continue
            if mode == "same_count" and K != M:
                continue

            if K <= M:
                matches = _monotonic_dp_match(s_rows, tpl_sys1)
                for ri, tj, msrc in matches:
                    r = s_rows[ri]
                    t = tpl_sys1[tj]
                    note = (
                        f"与模板页 P{template_page_no} 同序位拼接"
                        if msrc == "same_count"
                        else (
                            f"OCR 与模板页 P{template_page_no} 吻合"
                            if msrc == "ocr"
                            else f"按系统纵坐标 y={r['y_norm']:.2f} 拼接至模板 #{tj + 1}"
                        )
                    )
                    page_proposals.append(
                        {
                            "staff_id": int(r["staff_id"]),
                            "canonical_instrument": t["canonical_instrument"],
                            "players": list(t.get("players") or [t["canonical_instrument"]]),
                            "transposition_key": str(t.get("transposition_key") or "C"),
                            "grand_staff_group": t.get("grand_staff_group"),
                            "staff_type": str(t.get("staff_type") or "5-line"),
                            "status": "ok",
                            "match_source": msrc,
                            "match_note": note,
                        }
                    )
            else:
                # K > M: match M template tracks onto the K rows via reverse monotonic DP
                rev = _monotonic_dp_match(tpl_sys1, s_rows)
                matched_ri = {sj: (ti, msrc) for ti, sj, msrc in rev}
                for ri, r in enumerate(s_rows):
                    if ri in matched_ri:
                        ti, msrc = matched_ri[ri]
                        t = tpl_sys1[ti]
                        page_proposals.append(
                            {
                                "staff_id": int(r["staff_id"]),
                                "canonical_instrument": t["canonical_instrument"],
                                "players": list(t.get("players") or [t["canonical_instrument"]]),
                                "transposition_key": str(t.get("transposition_key") or "C"),
                                "grand_staff_group": t.get("grand_staff_group"),
                                "staff_type": str(t.get("staff_type") or "5-line"),
                                "status": "ok",
                                "match_source": msrc,
                                "match_note": f"扩展页按纵坐标拼接至模板 #{ti + 1}",
                            }
                        )
                    else:
                        page_proposals.append(
                            {
                                "staff_id": int(r["staff_id"]),
                                "canonical_instrument": r["canonical_instrument"],
                                "players": list(r.get("players") or [r["canonical_instrument"]]),
                                "transposition_key": str(r.get("transposition_key") or "C"),
                                "grand_staff_group": r.get("grand_staff_group"),
                                "staff_type": str(r.get("staff_type") or "5-line"),
                                "status": str(r.get("status") or "ok"),
                                "match_source": "fallback_generic",
                                "match_note": "超出模板行数的扩展行，请手动确认",
                            }
                        )

        if page_proposals:
            stitched_pages[pno] = page_proposals
            updated_pages.append(pno)
            total_rows += len(page_proposals)

    return {
        "ok": True,
        "template_page_no": int(template_page_no),
        "template_count": M,
        "mode": mode,
        "updated_pages": updated_pages,
        "total_rows_stitched": total_rows,
        "stitched_pages": stitched_pages,
    }


def apply_offline_manual_map(
    roster: dict[str, Any],
    out_dir: Path,
    pages_edits: list[dict[str, Any]],
    *,
    lang: str = "zh-CN",
) -> dict[str, Any]:
    """Apply user's manual per-page instrument & stitching edits locally (0 API calls),
    recompute global tracks & reports, and redraw affected numbered images."""
    from app.score_roster import (
        ensure_numbered_page_fresh,
        extract_conflict_summary,
        generate_markdown_report,
        recompute_roster_global,
    )

    pages_by_no: dict[int, dict[str, Any]] = {
        int(p.get("page_no") or 0): p for p in (roster.get("pages") or [])
    }
    patched_pages: list[int] = []
    edited_rows = 0

    for pe in pages_edits or []:
        pno = int(pe.get("page_no") or 0)
        pg = pages_by_no.get(pno)
        if not pg:
            continue
        st_by_id = {int(s.get("staff_id") or 0): s for s in (pg.get("resolved_staves") or [])}
        page_changed = False

        for ed in pe.get("staves") or []:
            sid = int(ed.get("staff_id") or 0)
            st = st_by_id.get(sid)
            if not st:
                continue

            new_status = str(ed.get("status") or "ok").strip()
            new_canon = str(ed.get("canonical_instrument") or "").strip()
            raw_players = ed.get("players")
            if isinstance(raw_players, list):
                new_players = [str(x).strip() for x in raw_players if str(x).strip()]
            elif isinstance(raw_players, str) and raw_players.strip():
                new_players = [x.strip() for x in re.split(r"[/,，、]+", raw_players) if x.strip()]
            else:
                new_players = [new_canon] if new_canon else []

            new_tk = str(ed.get("transposition_key") or "C").strip() or "C"
            new_st_type = str(ed.get("staff_type") or st.get("staff_type") or "5-line").strip() or "5-line"
            new_gsg = ed.get("grand_staff_group")
            if new_gsg in ("", None):
                new_gsg = None

            st["status"] = "false_positive" if new_status == "false_positive" else "ok"
            if new_canon:
                st["canonical_instrument"] = new_canon
            if new_players:
                st["players"] = new_players
            elif new_canon:
                st["players"] = [new_canon]
            st["transposition_key"] = new_tk
            st["user_transposition_key"] = new_tk
            st["staff_type"] = new_st_type
            st["grand_staff_group"] = new_gsg
            if ed.get("match_source"):
                st["match_source"] = str(ed.get("match_source"))
            if ed.get("match_note"):
                st["match_note"] = str(ed.get("match_note"))
            st["offline_manual_locked"] = (st.get("match_source") == "manual")
            page_changed = True
            edited_rows += 1

        if page_changed:
            pg["user_verified"] = True
            pg["needs_human_check"] = False
            patched_pages.append(pno)

    if patched_pages:
        roster["revision"] = int(roster.get("revision") or 1) + 1
        roster.setdefault("correction_history", []).append(
            {
                "timestamp": time.strftime("%H:%M:%S"),
                "user_message": f"纯本地手动配器与跨页拼接（{len(patched_pages)} 页 · {edited_rows} 行）",
                "reply": f"已按手动选择更新第 {', '.join(str(p) for p in sorted(patched_pages))} 页乐器归属并重算全曲声部总表。",
                "patched_pages": sorted(patched_pages),
            }
        )
        recompute_roster_global(roster, out_dir)

        # Invalidate cached numbered signatures & redraw patched pages cleanly
        for pno in patched_pages:
            sig_p = out_dir / "pages_numbered" / f"page_{pno:03d}_numbered.sig"
            try:
                if sig_p.exists():
                    sig_p.unlink()
            except Exception:
                pass
            try:
                ensure_numbered_page_fresh(roster, out_dir, pno, lang=lang)
            except Exception:
                pass

    summary = extract_conflict_summary(roster)
    md_text = generate_markdown_report(roster, lang=lang)
    return {
        "ok": True,
        "revision": int(roster.get("revision") or 1),
        "patched_pages": sorted(patched_pages),
        "rescanned_pages": [],
        "edited_rows": edited_rows,
        "reply": f"已完成纯本地手动配器与跨页拼接（更新 {len(patched_pages)} 页共 {edited_rows} 行），声部总表与编号图已刷新。",
        "markdown": md_text,
        "metrics": roster.get("metrics") or {},
        "active_music_pages": summary["active_music_pages"],
        "excluded_pages": summary["excluded_pages"],
        "conflicts": summary["conflicts"],
        "conflict_count": summary["conflict_count"],
        "issue_groups": summary["issue_groups"],
        "issue_group_count": summary["issue_group_count"],
        "total_issue_count": summary["total_issue_count"],
        "all_pages": summary["all_pages"],
        "correction_history": roster.get("correction_history") or [],
    }
