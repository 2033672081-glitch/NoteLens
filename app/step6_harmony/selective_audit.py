"""Zero-GT suspicious-span detector (Tight v3), +/-4 bar musical context dossier builder,
and selective LLM/Agent audit runner for NoteLens Step 6 Harmony.
"""
from __future__ import annotations

import bisect
import json
import re
from pathlib import Path
from typing import Any

from app.step6_harmony import nct_weighter as nw
from app.step6_harmony.bachi_runner import parse_note_pc
from app.step6_harmony.theory_postprocess import (
    QUAL_IV_LIST,
    _chord_pcs,
    resolve_functional_roman,
    respell_chord_symbols_from_xml,
)

PC_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

AUDIT_SYSTEM_PROMPT = """你是一位古典与浪漫时期和声分析复核专家。你将收到一份由本地和声模型筛选出的低置信度/高歧义片段清单（每个片段附带前后各 4 小节的实音低音线、高音旋律、软外音加权音级统计、当前局部调性与相邻预测和弦）。

复核准则（严格保守，宁缺毋滥）：
1. 优先利用前后 ±4 小节语境判断：对照模进序列、呈示/再现平行乐句、终止式准备（ii65/ii42 -> K64 -> V7 -> I）与离调解决目标，决定是否修正。
2. 线性低音延长保护（避免过度切分）：若前后小节均为同一主和弦/属和弦延长，且当前小节只是下行半音固定低音或伴奏辅助音摇动，保持原延长和弦，不强行拆成独立七和弦。
3. 增六和弦识别：遇到 b6 低音配 #4 与 1 音直接解决向 V 或 K64 时，明确识别德国/法国/意大利增六功能（Fr6 根音对应 V/V）。
4. 仅在谱面音高与前后语境构成确凿反证时输出修正补丁；支持单和弦改判，或在长时值事件内出现明显漏切时按小节线/正拍拆分为 splits。若原预测合理或确属两可，跳过不输出。

严格输出 JSON 数组（不要加多余解释），每条补丁格式为以下二选一：
- 单和弦修正: {"ev_idx": 40, "root": "C", "quality": "M", "bass": "C", "reason": "简短乐理依据"}
- 拆分漏切和弦: {"ev_idx": 69, "splits": [{"onset_qb": 165.0, "offset_qb": 168.0, "root": "C", "quality": "M", "bass": "C"}, {"onset_qb": 168.0, "offset_qb": 171.0, "root": "G", "quality": "D7", "bass": "D"}], "reason": "简短乐理依据"}
允许的 quality 值: "M", "m", "o", "+", "D7", "m7", "M7", "hdim7", "dim7"。"""

TMPL_POOL = [
    ("M",     (0, 4, 7)),
    ("m",     (0, 3, 7)),
    ("o",     (0, 3, 6)),
    ("D7",    (0, 4, 7, 10)),
    ("m7",    (0, 3, 7, 10)),
    ("M7",    (0, 4, 7, 11)),
    ("hdim7", (0, 3, 6, 10)),
    ("dim7",  (0, 3, 6, 9)),
]


def _score_template(prof: dict[int, float], tot: float, r: int, ivs: tuple[int, ...]) -> float:
    tpcs = {(r + iv) % 12 for iv in ivs}
    in_m = sum(prof.get(p, 0.0) for p in tpcs)
    out_m = tot - in_m
    cov = sum(1 for p in tpcs if prof.get(p, 0.0) >= 0.08 * tot) / len(tpcs)
    return (in_m - 0.65 * out_m) / tot + 0.12 * cov - (0.04 if len(ivs) == 4 else 0.0)


def detect_suspicious_spans(
    events: list[dict[str, Any]],
    xml_path: Path,
    *,
    max_ratio: float = 0.09,
    min_dur: float = 0.75,
    w_notes_and_bars: tuple[list[Any], set[float]] | None = None,
) -> list[dict[str, Any]]:
    """Pure zero-GT anomaly scorer (Tight v3) returning top suspicious events."""
    w_notes, barlines = (
        w_notes_and_bars if w_notes_and_bars is not None else nw.extract_weighted_notes(xml_path)
    )
    pedal_bars = nw.detect_pedal_bars(w_notes, barlines)
    sorted_bars = sorted(barlines)

    def bar_of(t: float) -> float | None:
        i = bisect.bisect_right(sorted_bars, t + 1e-4) - 1
        return sorted_bars[i] if i >= 0 else None

    def bar_idx_of(t: float) -> int:
        return max(0, bisect.bisect_right(sorted_bars, t + 1e-4) - 1)

    flagged: list[dict[str, Any]] = []
    for idx, e in enumerate(events):
        t0, t1 = e["onset_qb"], e["offset_qb"]
        dur = t1 - t0
        if dur < min_dur or e.get("root_pc") is None:
            continue
        prof = nw.weighted_pc_profile(w_notes, t0, t1)
        tot = sum(prof.values())
        if tot < 1.0:
            continue

        r_cur = e["root_pc"]
        q_cur = str(e.get("quality") or "M")
        cpcs = _chord_pcs(e)
        in_m = sum(prof.get(p, 0.0) for p in cpcs)
        fit_ratio = in_m / tot
        root_share = prof.get(r_cur, 0.0) / tot

        reasons: list[str] = []
        score = 0.0

        if fit_ratio < 0.72:
            score += (0.75 - fit_ratio) * 3.0
            reasons.append(f"音高拟合偏低({fit_ratio:.0%})")

        if root_share < 0.08:
            score += (0.10 - root_share) * 4.5
            reasons.append(f"根音缺失({root_share:.0%})")
        if fit_ratio < 0.78:
            if q_cur in ("M", "D7", "M7"):
                t3 = prof.get((r_cur + 4) % 12, 0.0) / tot
                if t3 < 0.04 and len(prof) >= 3:
                    score += 0.55
                    reasons.append("缺大三音")
            elif q_cur in ("m", "m7"):
                t3 = prof.get((r_cur + 3) % 12, 0.0) / tot
                if t3 < 0.04 and len(prof) >= 3:
                    score += 0.55
                    reasons.append("缺小三音")

        cur_ivs = next((ivs for q, ivs in TMPL_POOL if q == q_cur), (0, 4, 7))
        cur_sc = _score_template(prof, tot, r_cur, cur_ivs)
        alts: list[tuple[float, int, str]] = []
        for q_t, ivs_t in TMPL_POOL:
            for r_t in range(12):
                alts.append((_score_template(prof, tot, r_t, ivs_t), r_t, q_t))
        alts.sort(key=lambda x: -x[0])
        best_diff = next((a for a in alts if a[1] != r_cur), None)
        if best_diff is not None and (best_diff[0] - cur_sc) >= 0.14:
            margin = best_diff[0] - cur_sc
            score += margin * 3.4
            reasons.append(f"强竞争和弦({PC_NAMES[best_diff[1]]}{best_diff[2]})")

        k_pc = e.get("key_pc")
        if k_pc is not None:
            b6_s = prof.get((k_pc + 8) % 12, 0.0) / tot
            s4_s = prof.get((k_pc + 6) % 12, 0.0) / tot
            if b6_s >= 0.12 and s4_s >= 0.12 and q_cur == "D7":
                score += 0.35
                reasons.append("增六张力")

        b0 = bar_of(t0)
        ped_pc = pedal_bars.get(b0) if b0 is not None else None
        if ped_pc is not None and fit_ratio < 0.80:
            score += 0.30
            reasons.append(f"持续音({PC_NAMES[ped_pc]})")

        rn_s = str(e.get("roman", ""))
        if any(tok in rn_s for tok in ("#i", "#IV", "biii", "vii6", "bvii")) and fit_ratio < 0.88:
            score += 0.45
            reasons.append(f"罕见变化和弦({rn_s})")

        if dur >= 2.0:
            mid_t = 0.5 * (t0 + t1)
            p1 = nw.weighted_pc_profile(w_notes, t0, mid_t, step=0.5)
            p2 = nw.weighted_pc_profile(w_notes, mid_t, t1, step=0.5)
            n1 = sum(v * v for v in p1.values()) ** 0.5
            n2 = sum(v * v for v in p2.values()) ** 0.5
            if n1 > 0.5 and n2 > 0.5:
                sim12 = sum(v * p2.get(k, 0.0) for k, v in p1.items()) / (n1 * n2)
                if sim12 < 0.45:
                    score += (0.50 - sim12) * 1.4
                    reasons.append("内部和声突变")

        if score >= 0.45:
            weighted_score = score * (1.0 + 0.18 * min(dur, 4.0))
            m_start = bar_idx_of(t0) + 1
            m_end = bar_idx_of(max(t0, t1 - 0.05)) + 1
            flagged.append({
                "ev_idx": idx,
                "measure_start": m_start,
                "measure_end": m_end,
                "onset_qb": t0,
                "offset_qb": t1,
                "dur_qb": round(dur, 2),
                "roman": e.get("roman", ""),
                "chord_symbol": e.get("chord_symbol", ""),
                "local_key": e.get("local_key", ""),
                "score": round(weighted_score, 3),
                "reasons": reasons,
                "top_alts": [f"{PC_NAMES[r]}{q}({sc:.2f})" for sc, r, q in alts[:4]],
                "pedal_pc": ped_pc,
                "prof": {PC_NAMES[k]: round(v, 1) for k, v in sorted(prof.items(), key=lambda x: -x[1])[:7]},
            })

    flagged.sort(key=lambda x: -x["score"])
    cap = max(6, min(32, int(round(len(events) * max_ratio))))
    selected = flagged[:cap]
    selected.sort(key=lambda x: x["ev_idx"])
    return selected


def build_blind_context_dossier(
    events: list[dict[str, Any]],
    xml_path: Path,
    flagged: list[dict[str, Any]],
    *,
    ctx_bars: int = 4,
) -> str:
    """Build compact +/-4-measure musical context dossier for LLM or external Agent review."""
    w_notes, barlines = nw.extract_weighted_notes(xml_path)
    w_notes.sort(key=lambda x: x.onset_qb)
    onsets = [n.onset_qb for n in w_notes]
    sorted_bars = sorted(barlines)
    if not sorted_bars:
        return ""

    def bar_idx_of(t: float) -> int:
        return max(0, bisect.bisect_right(sorted_bars, t + 1e-4) - 1)

    def measure_summary(bi: int) -> str:
        b0 = sorted_bars[bi]
        b1 = sorted_bars[bi + 1] if bi + 1 < len(sorted_bars) else (max(e["offset_qb"] for e in events) if events else b0 + 4.0)
        hi = bisect.bisect_right(onsets, b1 + 1e-4)
        lo = bisect.bisect_left(onsets, b0 - 16.0)
        ms = [n for n in w_notes[lo:hi] if n.offset_qb > b0 + 1e-4 and n.onset_qb < b1 - 1e-4]
        if not ms:
            return f"m.{bi+1} [{b0:.1f}-{b1:.1f}]: REST"
        bass_seq, sop_seq = [], []
        t = b0 + 0.05
        while t < b1 - 1e-4:
            act = [n for n in ms if n.onset_qb <= t + 1e-4 and n.offset_qb > t + 1e-4]
            if act:
                low = min(act, key=lambda x: x.midi)
                high = max(act, key=lambda x: x.midi)
                bass_seq.append(f"{PC_NAMES[low.pc]}{low.midi // 12 - 1}")
                sop_seq.append(f"{PC_NAMES[high.pc]}{high.midi // 12 - 1}")
            else:
                bass_seq.append("-")
                sop_seq.append("-")
            t += 1.0
        prof = nw.weighted_pc_profile(w_notes, b0, b1, step=0.5)
        pstr = " ".join(f"{PC_NAMES[k]}:{v:.0f}" for k, v in sorted(prof.items(), key=lambda x: -x[1])[:5])
        chords = [
            f"{e.get('roman')}({PC_NAMES[e['root_pc']]}{e.get('quality')}/{PC_NAMES[e['bass_pc']] if e.get('bass_pc') is not None else '?'})"
            for e in events
            if e["offset_qb"] > b0 + 0.05 and e["onset_qb"] < b1 - 0.05 and e.get("root_pc") is not None
        ]
        k_ev = next((e for e in events if e["offset_qb"] > b0 + 0.05 and e["onset_qb"] < b1 - 0.05), None)
        k_lbl = k_ev.get("local_key", "?") if k_ev else "?"
        return (
            f"m.{bi+1:3d} [{b0:6.1f}-{b1:6.1f}] key={k_lbl:9s} | "
            f"BASS=[{' '.join(bass_seq)}] SOP=[{' '.join(sop_seq)}] | "
            f"PC=({pstr}) | PRED={' -> '.join(chords)}"
        )

    lines: list[str] = [f"=== NoteLens 疑难和声定向复核清单（共 {len(flagged)}/{len(events)} 处，前后 ±{ctx_bars} 小节） ===\n"]
    for item in flagged:
        idx = item["ev_idx"]
        e = events[idx]
        b_start = bar_idx_of(e["onset_qb"])
        b_end = bar_idx_of(max(e["onset_qb"], e["offset_qb"] - 0.05))
        lines.append(
            f"[CASE #{idx}] qb={e['onset_qb']:.1f}-{e['offset_qb']:.1f} (m.{b_start+1}-m.{b_end+1}) | "
            f"key={e.get('local_key')} | CUR={e.get('roman')} ({PC_NAMES[e['root_pc']]}{e.get('quality')}, "
            f"bass={PC_NAMES[e['bass_pc']] if e.get('bass_pc') is not None else '?'})"
        )
        lines.append(f"  Signals : {', '.join(item['reasons'])} | score={item['score']}")
        lines.append(f"  Span PC : {item['prof']} | Top alts: {', '.join(item['top_alts'])}")
        for bi in range(max(0, b_start - ctx_bars), min(len(sorted_bars), b_end + ctx_bars + 1)):
            mark = ">>>" if b_start <= bi <= b_end else "   "
            lines.append(f"  {mark} {measure_summary(bi)}")
        lines.append("")
    return "\n".join(lines)


def _norm_patch_qual(q_raw: str | None) -> str:
    s = str(q_raw or "M").strip()
    m = {
        "M": "M", "maj": "M", "major": "M", "": "M",
        "m": "m", "min": "m", "minor": "m",
        "o": "o", "dim": "o", "+": "+", "aug": "+",
        "D7": "D7", "7": "D7", "dom7": "D7",
        "m7": "m7", "min7": "m7", "M7": "M7", "maj7": "M7",
        "hdim7": "hdim7", "ø7": "hdim7", "m7b5": "hdim7",
        "dim7": "dim7", "o7": "dim7",
    }
    return m.get(s, "M")


def apply_audit_patches(
    events: list[dict[str, Any]],
    patches: list[dict[str, Any]],
    xml_path: Path,
    *,
    preserve_modern_symbols: bool = False,
) -> list[dict[str, Any]]:
    """Apply audit patches (single override or splits) and re-spell chord symbols cleanly."""
    patch_by_idx = {int(p["ev_idx"]): p for p in patches if "ev_idx" in p}
    out: list[dict[str, Any]] = []

    def make_ev(base_ev: dict[str, Any], spec: dict[str, Any], t0: float, t1: float) -> dict[str, Any]:
        e = {**base_ev, "onset_qb": round(t0, 4), "offset_qb": round(t1, 4)}
        explicit_sym = str(spec.get("chord_symbol") or "").strip()
        r_pc = parse_note_pc(spec.get("root"))
        if r_pc is None and explicit_sym:
            # Allow direct modern chord_symbol override even if root isn't repeated
            e.update({
                "chord_symbol": explicit_sym,
                "chord_symbol_override": explicit_sym,
                "audited": True,
                "audit_reason": str(spec.get("reason") or ""),
            })
            if spec.get("roman"):
                e["roman_override"] = str(spec["roman"]).strip()
            if "func_override" in spec:
                fo = str(spec.get("func_override") or "").strip().lower()
                e["func_override"] = fo if fo in ("color", "passing") else ""
            return e
        if r_pc is None:
            if "func_override" in spec:
                fo = str(spec.get("func_override") or "").strip().lower()
                e["func_override"] = fo if fo in ("color", "passing") else ""
            return e
        q = _norm_patch_qual(spec.get("quality"))
        b_pc = parse_note_pc(spec.get("bass")) if spec.get("bass") else e.get("bass_pc")
        ivs = QUAL_IV_LIST.get(q, (0, 4, 7))
        if b_pc is None or (b_pc - r_pc) % 12 not in ivs:
            b_pc = r_pc
        inv = ivs.index((b_pc - r_pc) % 12)
        e.update({
            "root_pc": r_pc, "quality": q, "bass_pc": b_pc, "inversion": inv,
            "audited": True, "audit_reason": str(spec.get("reason") or ""),
        })
        if explicit_sym:
            e["chord_symbol"] = explicit_sym
            e["chord_symbol_override"] = explicit_sym
        if spec.get("roman"):
            e["roman_override"] = str(spec["roman"]).strip()
        if "func_override" in spec:
            fo = str(spec.get("func_override") or "").strip().lower()
            e["func_override"] = fo if fo in ("color", "passing") else ""
        return e

    for idx, orig in enumerate(events):
        p = patch_by_idx.get(idx)
        if p is None:
            ev_keep = dict(orig)
            if preserve_modern_symbols and ev_keep.get("chord_symbol"):
                ev_keep["chord_symbol_override"] = ev_keep["chord_symbol"]
            out.append(ev_keep)
        elif isinstance(p.get("splits"), list) and p["splits"]:
            for sp in p["splits"]:
                t0, t1 = float(sp["onset_qb"]), float(sp["offset_qb"])
                if t1 > t0 + 1e-4:
                    ev_sp = make_ev(orig, sp, t0, t1)
                    if p.get("reason") and not ev_sp.get("audit_reason"):
                        ev_sp["audit_reason"] = str(p["reason"])
                    out.append(ev_sp)
        else:
            out.append(make_ev(orig, p, orig["onset_qb"], orig["offset_qb"]))

    for i, e in enumerate(out):
        if not e.get("audited"):
            continue
        if e.get("roman_override"):
            e["roman"] = e.pop("roman_override")
            continue
        if preserve_modern_symbols:
            continue
        nxt = out[i + 1] if i + 1 < len(out) else None
        rn, deg, ref_root = resolve_functional_roman(e, nxt)
        if e.get("quality") == "dim7" and ref_root is not None:
            e["root_pc"] = ref_root
            diff = (e["bass_pc"] - ref_root) % 12
            e["inversion"] = {0: 0, 3: 1, 6: 2, 9: 3}.get(diff, e["inversion"])
        e["roman"] = rn
        e["degree"] = deg

    spelled = respell_chord_symbols_from_xml(out, xml_path)
    for e in spelled:
        if e.get("chord_symbol_override"):
            e["chord_symbol"] = e.pop("chord_symbol_override")
    return spelled


def parse_llm_patch_json(text: str) -> list[dict[str, Any]]:
    """Robustly extract a JSON list of patches from LLM markdown/text output."""
    s = str(text or "").strip()
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", s, re.IGNORECASE)
    if m:
        s = m.group(1).strip()
    start = s.find("[")
    end = s.rfind("]")
    if start != -1 and end > start:
        s = s[start : end + 1]
    data = json.loads(s)
    if isinstance(data, dict) and isinstance(data.get("patches"), list):
        return data["patches"]
    if isinstance(data, list):
        return [x for x in data if isinstance(x, dict)]
    return []


def run_llm_selective_audit(
    events: list[dict[str, Any]],
    xml_path: Path,
    flagged: list[dict[str, Any]],
) -> dict[str, Any]:
    """Execute selective +/-4 bar audit using NoteLens's configured LLM API, or return dossier for Agent."""
    dossier = build_blind_context_dossier(events, xml_path, flagged, ctx_bars=4)
    from app.llm_config import load_config

    cfg = load_config()
    if not (cfg.get("enabled") and str(cfg.get("api_key") or "").strip()):
        return {
            "mode": "agent_dossier",
            "applied": False,
            "patches": [],
            "dossier": dossier,
            "system_prompt": AUDIT_SYSTEM_PROMPT,
            "message": "当前未启用外部 LLM API，已生成前后 ±4 小节疑难摘要，可复制交由外部 Agent 复核后粘贴 JSON 补丁应用。",
        }

    from app.llm_client import chat as llm_chat

    reply = llm_chat(
        user_text=dossier,
        system_prompt=AUDIT_SYSTEM_PROMPT,
        cfg=cfg,
    )
    raw_text = str(reply.get("text") or "")
    patches = parse_llm_patch_json(raw_text)
    updated = apply_audit_patches(events, patches, xml_path) if patches else events
    return {
        "mode": "llm_api",
        "applied": True,
        "patches": patches,
        "events": updated,
        "raw_reply": raw_text,
        "dossier": dossier,
        "message": f"AI 复核完成：审查 {len(flagged)} 处疑难片段，应用 {len(patches)} 处修正。",
    }
