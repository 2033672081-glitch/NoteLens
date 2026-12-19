"""NoteLens Step 6 Deterministic Musical Form Feature Extractor & Protocol.

Extracts general, piece-agnostic structural signals directly from MusicXML:
  - Concert-pitch note extraction + intensity-invariant bar chroma (reusing Step 6)
  - Absolute SSM + 12-semitone Transposition-Invariant SSM (TI-SSM)
  - Constant-Shift Zero-Mean (Pearson) diagonal recurrence spans (EXACT & TRANS +/-kst)
  - Multi-scale Foote checkerboard novelty curves (L = 4, 8, 12, 16 bars)
  - Harmonic periodicity autocorrelation (Theme & Variations / Passacaglia)
  - Deterministic bass/dominant pedals (<DOM_PEDAL>, <BASS_PEDAL>), cadential elisions (<ELISION>),
    OMR merged 2x bars (<MERGED_2X>, <MIDBAR_SHIFT>), texture jumps (<TEX_JUMP>), and modulating bridges
  - Compact 1-line-per-bar whole-piece Form Dossier for independent parallel Form analysis
"""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .counterpoint_salience import (
    extract_score_notes_with_inheritance,
    synthesize_acoustic_chroma,
)

# Krumhansl-Schmuckler key profiles (major / minor)
_MAJOR_PROF = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float64)
_MINOR_PROF = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float64)
_MAJOR_PROF = (_MAJOR_PROF - _MAJOR_PROF.mean()) / (_MAJOR_PROF.std() + 1e-9)
_MINOR_PROF = (_MINOR_PROF - _MINOR_PROF.mean()) / (_MINOR_PROF.std() + 1e-9)

_PC_SHARP = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
_PC_FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]

FORM_TYPE_ZH: dict[str, str] = {
    "sonata": "奏鸣曲式",
    "sonata_without_development": "无展开部奏鸣曲式",
    "sonata_rondo": "奏鸣回旋曲式",
    "rondo_three_episodes": "三插部拱形回旋曲式",
    "rondo": "回旋曲式",
    "theme_and_variations": "主题与变奏",
    "ternary": "三部曲式",
    "ternary_modified_strophic": "变化分节三部曲式",
    "binary": "二部曲式",
    "fugue": "赋格 / 复调结构",
    "verse_chorus": "主副歌结构",
    "free_episodic": "自由分节结构",
    "hybrid": "混合曲式",
    "through_composed": "通谱结构",
}

FORM_ANALYSIS_PROMPT_RULES = """# NoteLens 曲式结构精算规范（独立并行 · 零上游和声污染）

你正在执行 NoteLens 第 6 步中的「独立曲式结构精算」任务。本任务与阶段一和声切片**完全独立并行**，仅依据 `form_dossier.txt`（常数移调皮尔逊 TI-SSM、Foote 多尺度新奇度、持续音、叠入、合并小节与织体跳变特征）与原始只读 MusicXML 进行判断，不等待也不依赖上游和声大模型结果。

## 一、两阶段通用乐理推理纪律

### 阶段 A：宏观曲式骨架（`form_type` + `macro_sections`）
1. 从以下体裁中选择最贴合乐谱实际结构的 `form_type`（允许对非教科书原创作品选用自由/混合类型，不强行套古典模板）：
   `sonata` | `sonata_without_development` | `sonata_rondo` | `rondo_three_episodes` | `rondo` | `theme_and_variations` | `ternary` | `ternary_modified_strophic` | `binary` | `fugue` | `verse_chorus` | `free_episodic` | `hybrid` | `through_composed`
2. 宏观分组原则：
   - `sonata`：`Exposition`（呈示部）| `Development`（展开部）| `Recapitulation`（再现部），视实际乐谱附可选 `Intro` / `Coda`。
   - `sonata_without_development`（小奏鸣曲/无展开部奏鸣曲）：仅有 `Exposition` → `Recapitulation`（切勿凭想象虚构不存在的展开部）。
   - `sonata_rondo`：`R` | `B1`（第一副部组）| `R` | `E`（中部插部与回归准备）| `R` | `B2`（主调再现副部组）| `R` | `Coda`。若第三叠部缩短并直接经短连接过渡进入 `B2`，将该缩短叠部与短过渡整体保留在 `R` 中直至 `B2` 真正进入。
   - `rondo_three_episodes`：若呈三部同心镜像拱形对称（`[Intro] | Part1(R+TR1+E1) | Part2(E2+TR3+R+TR1+E3) | Part3(TR4+E1'+TR3+R+Coda)`），按三部拱形分组；`Part2` 起点落在 `E2` 真正稳定开启处，不落在 `E1` 末尾短暂转调尾句上。
   - `theme_and_variations`：`Theme`、`Var1`..`VarN`、`Finale`/`Coda`。重点核查尾部出现 `<MERGED_2X>` 或 `<MIDBAR_SHIFT>` 的小节（核查 MusicXML 实音，防止小节内半程切入 `Finale` 漏检）。
   - `ternary` / `ternary_modified_strophic`：可选 `Intro` + `A` + `B` + `A'`（可选 `Coda`）。若无 `A'` 再现，应如实判为 `binary` 或 `free_episodic`。
   - `verse_chorus` / `free_episodic` / `hybrid`：对流行、影视、现代或自由原创曲目，按实际边界与相似性聚类（`Intro`、`A`、`B`、`A'`、`Bridge`、`Coda` 等）诚实输出。

### 阶段 B：细粒度功能段落（`fine_sections` · 中国音乐学院通用曲式功能体系）
1. **标准曲式功能命名与内部细分**（按实际谱面结构标出，不凭空捏造不存在的段落）：
   - **奏鸣曲式（`sonata` / `sonata_without_development`）**：
     * 呈示部 / 再现部：区分 `引子`（如有、`Intro`）→ `主部`（`T1` / `T1'`）→ `连接部`（`TR` / `TR'`）→ `副部`（`T2` / `T2'`）→ `结束部`（`C` / `C'`）→ `尾声`（如有、`Coda`）。
     * 展开部：按实际展开层次细分为 `展开部引入`（`Dev_Intro` / `Dev1`）→ `展开中心`（`Dev_Core` / `Dev2`）→ `属准备`（`Dev_Retrans` / `Dev3`）；若展开部很短（< 16 小节）无法三分，按实合并。
   - **奏鸣回旋曲式（`sonata_rondo`）**：
     * 宏观保留叠部/插部大架，**细粒度须拆清内部曲式功能**：叠部标 `主部（叠部 A）`（`R`）；第一副部组拆出 `连接部`（`TR`）→ `副部（第一插部 B）`（`B1`）→ `结束部`（如有，`C`）→ `回归连接（属准备）`（`Retrans`）；中部 `E` 若为对比插部标 `中部插部（C）` + `回归连接（属准备）`，若为展开性中部则细分 `展开部引入 → 展开中心 → 属准备`；再现副部组拆出 `连接部` → `主调副部再现（B'）` → `结束部 / 尾声`。
   - **回旋 / 单三 / 复三 / 二部 / 变奏曲式**：
     * 明确区分 `引子`、`主部/叠部`、`连接部`、`对比中段/插部`、`回归连接（属准备）`、`再现段`、`尾声`。
   - **句法功能注记**：每段的 `evidence` 字段顺带注明内部句法与收束特征（如乐段/乐句、呈示与巩固、扩充、补充、半终止 HC、完满正格终止 PAC、终止叠入），不把单句补充强拆成独立细粒度段。
2. **严格粒度纪律**：严禁输出相邻两个相同 `canonical` 标签的细粒度段落（如禁止连续 `T2 -> T2`、`E1 -> E1`、`TR -> TR`）；内部乐句细化写入 `"evidence"` 或 `"notes"` 字段。
3. **常数移调自相似对称性（Section 3）**：Section 3 的 `EXACT` 与 `TRANS(+/-kst)` 区间是高置信度结构锚点，保证对应再现段与反复连接段边界对称、功能一致。
4. **主调属持续音回归锚定（Section 2b）**：若某 `EXACT` 叠部或再现部紧邻之前存在长时值主调属持续音（`V <PC>`，len >= 6），且在 Section 3 中可见前后反复对应，将回归连接 / 属准备（`Retrans` / `TR` / `Dev_Retrans`）起点锚定在该属持续音开启处。
5. **短收尾 vs 独立连接段**：稳定插部末尾 6–12 小节的动机性转调收尾若直接引向 `<TEX_JUMP>` + 调性稳定（`mod` 回落至 `1–2`）的新插部或主调属持续音回归段，归入原插部内，不拆碎出微小过渡段。
6. **终止叠入边界对齐（`<ELISION>` / `PACe` / `IACe`）**：在候选叠入与 `<MERGED_2X>` 小节处直接核查 MusicXML 实音；若第 `k` 小节第 1 拍解决前段且同小节中后拍开启后段，将前段 `end_measure` 与后段 `start_measure` 均标为 `k` 并置 `elision_end: true` / `elision_start: true`；若第 `k` 小节后存在休止、延长号或双纵线 `||`，后段从 `k + 1` 开始。

## 二、输出 JSON 格式（写至 `agent_form.json`）

```json
{
  "form_type": "sonata",
  "form_type_zh": "奏鸣曲式",
  "home_key": "F minor",
  "macro_sections": [
    {
      "label": "呈示部",
      "canonical": "Exposition",
      "start_measure": 1,
      "end_measure": 49,
      "elision_start": false,
      "elision_end": false,
      "key": "F minor -> Ab major",
      "evidence": "简短中文乐理依据"
    }
  ],
  "fine_sections": [
    {
      "label": "主部主题 T1",
      "canonical": "T1",
      "start_measure": 1,
      "end_measure": 10,
      "elision_start": false,
      "elision_end": true,
      "key": "F minor",
      "evidence": "简短中文乐理依据"
    }
  ],
  "rationale": "2-3 句平实中文全曲曲式综述（不写抒情比喻）"
}
```
"""


def _key_name(tonic: int, mode: str, prefer_flat: bool = False) -> str:
    tbl = _PC_FLAT if prefer_flat else _PC_SHARP
    return f"{tbl[tonic % 12]} {mode}"


def extract_xml_structural_cues(xml_path: Path, *, strip_text_labels: bool = False) -> dict[int, dict[str, Any]]:
    """Parse explicit engraved structural cues per measure: barlines, repeats, fermatas, key/time changes."""
    cues: dict[int, dict[str, Any]] = {}
    tree = ET.parse(xml_path)
    root = tree.getroot()
    parts = root.findall(".//part")
    if not parts:
        return cues

    for p_idx, part in enumerate(parts):
        m_seq = 0
        for m_el in part.findall("measure"):
            num_str = m_el.attrib.get("number", "")
            try:
                m_num = int(num_str)
            except Exception:
                m_seq += 1
                m_num = m_seq
            if m_num <= 0:
                m_seq += 1
                m_num = m_seq
            else:
                m_seq = m_num
            rec = cues.setdefault(m_num, {
                "left_repeat": False,
                "right_repeat": False,
                "double_bar": False,
                "final_bar": False,
                "fermata": False,
                "key_change": None,
                "time_change": None,
                "words": [],
            })
            for bl in m_el.findall("barline"):
                loc = bl.attrib.get("location", "right")
                style = (bl.findtext("bar-style") or "").strip()
                rep = bl.find("repeat")
                if rep is not None:
                    d = rep.attrib.get("direction", "")
                    if d == "forward":
                        rec["left_repeat"] = True
                    elif d == "backward":
                        rec["right_repeat"] = True
                if style == "light-light":
                    rec["double_bar"] = True
                elif style == "light-heavy" and loc == "right":
                    rec["final_bar"] = True
            if m_el.find(".//fermata") is not None:
                rec["fermata"] = True
            if p_idx == 0:
                attr = m_el.find("attributes")
                if attr is not None:
                    kf = attr.findtext("key/fifths")
                    if kf is not None:
                        try:
                            rec["key_change"] = int(kf)
                        except Exception:
                            pass
                    beats = attr.findtext("time/beats")
                    btype = attr.findtext("time/beat-type")
                    if beats and btype:
                        rec["time_change"] = f"{beats}/{btype}"
                if not strip_text_labels:
                    for w in m_el.findall(".//direction-type/words"):
                        t = (w.text or "").strip()
                        if t and len(t) <= 28 and t not in rec["words"]:
                            rec["words"].append(t)
                    for reh in m_el.findall(".//direction-type/rehearsal"):
                        t = (reh.text or "").strip()
                        if t and len(t) <= 12:
                            tag = f"[{t}]"
                            if tag not in rec["words"]:
                                rec["words"].append(tag)
    return cues


def estimate_local_keys(bar_chroma: np.ndarray, total_bars: int, win: int = 4) -> list[dict[str, Any]]:
    """Estimate sliding-window local key and key-change flux per bar."""
    out: list[dict[str, Any]] = []
    if total_bars <= 0:
        return out
    g_vec = bar_chroma.sum(axis=0)
    g_norm = (g_vec - g_vec.mean()) / (g_vec.std() + 1e-9)
    best_g = (-1e9, 0, "major")
    for t in range(12):
        cm = float(np.dot(np.roll(g_norm, -t), _MAJOR_PROF))
        cn = float(np.dot(np.roll(g_norm, -t), _MINOR_PROF))
        if cm > best_g[0]:
            best_g = (cm, t, "major")
        if cn > best_g[0]:
            best_g = (cn, t, "minor")
    prefer_flat = best_g[1] in {5, 10, 3, 8, 1} or (best_g[2] == "minor" and best_g[1] in {0, 5, 7, 2, 10})

    for i in range(total_bars):
        lo = max(0, i - win // 2)
        hi = min(total_bars, i + win - win // 2)
        v = bar_chroma[lo:hi].sum(axis=0)
        if v.sum() < 1e-6:
            out.append({"tonic": best_g[1], "mode": best_g[2], "key": _key_name(best_g[1], best_g[2], prefer_flat), "conf": 0.0})
            continue
        vn = (v - v.mean()) / (v.std() + 1e-9)
        scores = []
        for t in range(12):
            scores.append((float(np.dot(np.roll(vn, -t), _MAJOR_PROF)), t, "major"))
            scores.append((float(np.dot(np.roll(vn, -t), _MINOR_PROF)), t, "minor"))
        scores.sort(reverse=True)
        top_s, top_t, top_m = scores[0]
        sec_s = scores[1][0]
        out.append({
            "tonic": top_t,
            "mode": top_m,
            "key": _key_name(top_t, top_m, prefer_flat),
            "conf": round(max(0.0, top_s - sec_s), 3),
        })
    return out


def compute_ssm_and_novelty(bar_chroma: np.ndarray, rhythm_feats: np.ndarray) -> dict[str, Any]:
    """Compute absolute SSM, transposition-invariant SSM (TI-SSM), shift matrix, and multi-scale Foote novelty."""
    n = bar_chroma.shape[0]
    c_norm = bar_chroma / (np.linalg.norm(bar_chroma, axis=1, keepdims=True) + 1e-9)
    r_norm = rhythm_feats / (np.linalg.norm(rhythm_feats, axis=1, keepdims=True) + 1e-9)

    abs_ssm = np.clip(c_norm @ c_norm.T, 0.0, 1.0)
    rhy_ssm = np.clip(r_norm @ r_norm.T, 0.0, 1.0)

    ti_ssm = np.zeros((n, n), dtype=np.float64)
    ti_shift = np.zeros((n, n), dtype=np.int32)
    for sh in range(12):
        rolled = np.roll(c_norm, sh, axis=1)
        sim = np.clip(c_norm @ rolled.T, 0.0, 1.0)
        bonus = 0.015 if sh == 0 else 0.0
        mask = (sim + bonus) > (ti_ssm + (0.015 * (ti_shift == 0)))
        ti_ssm = np.where(mask, sim, ti_ssm)
        ti_shift = np.where(mask, sh, ti_shift)

    comb_ssm = 0.65 * ti_ssm + 0.35 * rhy_ssm

    def foote_novelty(S: np.ndarray, L: int) -> np.ndarray:
        if n < 2 * L + 1:
            return np.zeros(n, dtype=np.float64)
        idx = np.arange(-L, L) + 0.5
        xx, yy = np.meshgrid(idx, idx)
        gauss = np.exp(-(xx**2 + yy**2) / (2.0 * (0.5 * L) ** 2))
        sign = np.where((xx * yy) > 0, 1.0, -1.0)
        kern = sign * gauss
        kern /= (np.abs(kern).sum() + 1e-9)
        nov = np.zeros(n, dtype=np.float64)
        for i in range(L, n - L + 1):
            patch = S[i - L : i + L, i - L : i + L]
            nov[i] = max(0.0, float(np.sum(patch * kern)))
        mx = nov.max()
        if mx > 1e-9:
            nov /= mx
        return nov

    nov_by_scale = {}
    for L in (4, 8, 12, 16):
        nov_by_scale[L] = (0.5 * foote_novelty(abs_ssm, L) + 0.5 * foote_novelty(comb_ssm, L))

    lags = {}
    for lag in range(4, min(40, n // 2 + 1)):
        diag = np.diag(abs_ssm, k=lag)
        ti_diag = np.diag(ti_ssm, k=lag)
        lags[lag] = (round(float(diag.mean()), 3), round(float(ti_diag.mean()), 3))

    return {
        "abs_ssm": abs_ssm,
        "ti_ssm": ti_ssm,
        "ti_shift": ti_shift,
        "comb_ssm": comb_ssm,
        "nov_by_scale": nov_by_scale,
        "lags": lags,
    }


def extract_diagonal_recurrences(bar_chroma: np.ndarray, rhythm_feats: np.ndarray, min_len: int = 4) -> list[dict[str, Any]]:
    """Find contiguous diagonal spans with a CONSTANT transposition shift along the entire span.

    Uses zero-mean (Pearson) bar chroma correlation per fixed shift sh in 0..11 so unrelated
    diatonic bars do not falsely match via per-bar shift jumping.
    """
    n = bar_chroma.shape[0]
    if n < min_len * 2:
        return []
    c_zero = bar_chroma - bar_chroma.mean(axis=1, keepdims=True)
    c_norm = c_zero / (np.linalg.norm(c_zero, axis=1, keepdims=True) + 1e-9)
    r_norm = rhythm_feats / (np.linalg.norm(rhythm_feats, axis=1, keepdims=True) + 1e-9)
    rhy_ssm = np.clip(r_norm @ r_norm.T, 0.0, 1.0)

    spans: list[dict[str, Any]] = []
    for sh in range(12):
        rolled = np.roll(c_norm, sh, axis=1)
        c_sim = c_norm @ rolled.T
        comb = 0.72 * np.clip(c_sim, 0.0, 1.0) + 0.28 * rhy_ssm
        sh_signed = sh if sh <= 6 else sh - 12

        for lag in range(max(min_len, 4), n - min_len + 1):
            diag_c = np.diag(c_sim, k=lag)
            diag_m = np.diag(comb, k=lag)
            i = 0
            while i < len(diag_c):
                if diag_c[i] >= 0.68 and diag_m[i] >= 0.74:
                    j = i
                    gap = 0
                    while j < len(diag_c):
                        if diag_c[j] >= 0.56 and diag_m[j] >= 0.66:
                            gap = 0
                            j += 1
                        elif gap == 0 and j + 1 < len(diag_c) and diag_c[j + 1] >= 0.68:
                            gap = 1
                            j += 1
                        else:
                            break
                    while j > i and diag_c[j - 1] < 0.56:
                        j -= 1
                    length = j - i
                    if length >= min_len:
                        mean_c = float(diag_c[i:j].mean())
                        mean_m = float(diag_m[i:j].mean())
                        if mean_c >= 0.64 and mean_m >= 0.72:
                            spans.append({
                                "src_start": i + 1,
                                "src_end": j,
                                "dst_start": i + lag + 1,
                                "dst_end": j + lag,
                                "len": length,
                                "shift_st": sh_signed,
                                "sim": round(mean_m, 3),
                                "csim": round(mean_c, 3),
                            })
                    i = max(j, i + 1)
                else:
                    i += 1

    spans.sort(key=lambda x: (-(x["len"] * (x["csim"] - 0.45)), -x["sim"], abs(x["shift_st"])))
    kept: list[dict[str, Any]] = []
    for sp in spans:
        dup = False
        for k in kept:
            s_ov = max(0, min(sp["src_end"], k["src_end"]) - max(sp["src_start"], k["src_start"]) + 1)
            d_ov = max(0, min(sp["dst_end"], k["dst_end"]) - max(sp["dst_start"], k["dst_start"]) + 1)
            if s_ov >= 0.65 * sp["len"] and d_ov >= 0.65 * sp["len"]:
                dup = True
                break
        if not dup:
            kept.append(sp)
        if len(kept) >= 40:
            break
    kept.sort(key=lambda x: (x["src_start"], x["dst_start"]))
    return kept


def detect_cadence_and_bar_stats(
    notes: list[dict[str, Any]],
    total_bars: int,
    bar_beats: dict[int, float],
    local_keys: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Extract per-bar texture, register, melodic contour, bass, chord root proxy, and cadence candidates."""
    by_bar: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for nt in notes:
        by_bar[int(nt["measure"])].append(nt)

    stats: list[dict[str, Any]] = []
    rhythm_mat = np.zeros((total_bars, 8), dtype=np.float64)

    for m in range(1, total_bars + 1):
        nts = by_bar.get(m, [])
        blen = float(bar_beats.get(m, 4.0) or 4.0)
        if not nts:
            stats.append({
                "m": m, "n_notes": 0, "bar_q": round(blen, 2), "density": 0.0,
                "hi_midi": 0, "lo_midi": 0, "span": 0, "tail_rest": True,
                "bass_pc": None, "bass_end": None, "top_pc": None, "top_end": None,
                "cadence": "", "elision_cand": False, "midbar_shift": False,
                "elision_shape": False, "rhythm_tag": "REST",
            })
            continue
        midis = [int(n["midi"]) for n in nts]
        durs = [float(n["dur"]) for n in nts]
        onsets = [float(n["beat"]) for n in nts]
        max_end = max(o + d for o, d in zip(onsets, durs))
        last_onset = max(onsets)
        tail_rest = (max_end < blen + 0.55) or (last_onset < blen * 0.55)

        b1_notes = [n for n in nts if float(n["beat"]) < 1.5]
        end_notes = [n for n in nts if float(n["beat"]) >= max(1.0, last_onset - 0.1)]
        bass_b1 = min(b1_notes, key=lambda x: x["midi"])["midi"] % 12 if b1_notes else min(midis) % 12
        top_b1 = max(b1_notes, key=lambda x: x["midi"])["midi"] % 12 if b1_notes else max(midis) % 12
        bass_end = min(end_notes, key=lambda x: x["midi"])["midi"] % 12 if end_notes else bass_b1
        top_end = max(end_notes, key=lambda x: x["midi"])["midi"] % 12 if end_notes else top_b1

        long_cnt = sum(1 for d in durs if d >= 1.5)
        q_cnt = sum(1 for d in durs if 0.75 <= d < 1.5)
        e_cnt = sum(1 for d in durs if 0.35 <= d < 0.75)
        f_cnt = sum(1 for d in durs if d < 0.35)
        tot = max(1, len(durs))
        uniq_onsets = len({round(o, 2) for o in onsets})
        poly = len(durs) / max(1, uniq_onsets)

        rhythm_mat[m - 1] = [
            long_cnt / tot,
            q_cnt / tot,
            e_cnt / tot,
            f_cnt / tot,
            min(1.0, len(nts) / (blen * 8.0)),
            (float(np.mean(midis)) - 36.0) / 48.0,
            min(1.0, (max(midis) - min(midis)) / 48.0),
            min(1.0, poly / 4.0),
        ]

        if f_cnt / tot >= 0.45:
            rtag = "16th+"
        elif e_cnt / tot >= 0.45:
            rtag = "8th"
        elif long_cnt / tot >= 0.35:
            rtag = "long"
        else:
            rtag = "qtr"

        half_pt = 1.0 + 0.5 * blen
        h1_nts = [n for n in nts if float(n["beat"]) < half_pt]
        h2_nts = [n for n in nts if float(n["beat"]) >= half_pt]
        h1_mean = float(np.mean([n["midi"] for n in h1_nts])) if h1_nts else 0.0
        h2_mean = float(np.mean([n["midi"] for n in h2_nts])) if h2_nts else 0.0
        midbar_shift = (
            len(h1_nts) >= 2 and len(h2_nts) >= 2
            and (abs(h2_mean - h1_mean) >= 9.0 or (len(h2_nts) >= 2.2 * len(h1_nts) and len(h2_nts) >= 6))
        )
        b1_dur_max = max((float(n["dur"]) for n in b1_notes), default=0.0)
        elision_shape = (len(h2_nts) >= 2 and not tail_rest and b1_dur_max >= 0.5)

        stats.append({
            "m": m,
            "n_notes": len(nts),
            "bar_q": round(blen, 2),
            "density": round(len(nts) / max(0.5, blen), 2),
            "hi_midi": max(midis),
            "lo_midi": min(midis),
            "span": max(midis) - min(midis),
            "tail_rest": tail_rest,
            "bass_pc": bass_b1,
            "bass_end": bass_end,
            "top_pc": top_b1,
            "top_end": top_end,
            "cadence": "",
            "elision_cand": False,
            "midbar_shift": midbar_shift,
            "elision_shape": elision_shape,
            "rhythm_tag": rtag,
        })

    for i in range(1, total_bars):
        prev_s = stats[i - 1]
        cur_s = stats[i]
        lk = local_keys[i]
        tonic = lk["tonic"]
        dom = (tonic + 7) % 12
        subm = (tonic + (9 if lk["mode"] == "major" else 8)) % 12
        pb = prev_s.get("bass_end")
        cb = cur_s.get("bass_pc")
        ct = cur_s.get("top_pc")
        is_pause = cur_s["tail_rest"] or cur_s["rhythm_tag"] == "long" or cur_s["n_notes"] <= max(2, prev_s["n_notes"] // 2)

        if pb == dom and cb == tonic and is_pause:
            cur_s["cadence"] = "PAC" if ct == tonic else "IAC"
        elif pb == dom and cb == tonic and cur_s.get("elision_shape"):
            cur_s["cadence"] = "PACe" if ct == tonic else "IACe"
            cur_s["elision_cand"] = True
        elif pb == dom and cb == subm and is_pause:
            cur_s["cadence"] = "DC"
        elif cb == dom and cur_s["tail_rest"] and cur_s["rhythm_tag"] in ("long", "qtr"):
            cur_s["cadence"] = "HC"
        elif cur_s.get("bass_end") == dom and cur_s["tail_rest"]:
            cur_s["cadence"] = "HC?"

    return stats, rhythm_mat


def build_form_dossier(
    xml_path: str | Path,
    *,
    strip_text_labels: bool = False,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Compute intensity-invariant acoustic chroma + constant-shift TI-SSM form dossier."""
    xml_p = Path(xml_path)
    notes, total_bars, _key_by_bar, bar_beats, _ = extract_score_notes_with_inheritance(xml_p)
    if total_bars <= 0:
        dossier_text = "# NoteLens Musical Form Dossier (v3)\ntotal_measures=0\n"
        result = {
            "xml": str(xml_p),
            "total_measures": 0,
            "novelty_peaks": [],
            "top_lags": [],
            "recurrences": [],
            "dossier_chars": len(dossier_text),
        }
        if out_dir is not None:
            od = Path(out_dir)
            od.mkdir(parents=True, exist_ok=True)
            (od / "form_dossier.txt").write_text(dossier_text, encoding="utf-8")
            (od / "form_prompt_rules.md").write_text(FORM_ANALYSIS_PROMPT_RULES, encoding="utf-8")
            (od / "form_features.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return result

    cues = extract_xml_structural_cues(xml_p, strip_text_labels=strip_text_labels)

    audio_chroma = synthesize_acoustic_chroma(notes, total_bars, bar_beats)
    bar_chroma = np.zeros((total_bars, 12), dtype=np.float64)
    for (m, _b), vec in audio_chroma.items():
        if 1 <= m <= total_bars:
            bar_chroma[m - 1] += np.asarray(vec, dtype=np.float64)

    local_keys = estimate_local_keys(bar_chroma, total_bars, win=4)
    stats, rhythm_mat = detect_cadence_and_bar_stats(notes, total_bars, bar_beats, local_keys)
    ssm_info = compute_ssm_and_novelty(bar_chroma, rhythm_mat)
    recurrences = extract_diagonal_recurrences(bar_chroma, rhythm_mat, min_len=4)

    mod_rate = []
    for i in range(total_bars):
        lo, hi = max(0, i - 3), min(total_bars, i + 4)
        uniq = len({local_keys[k]["key"] for k in range(lo, hi)})
        mod_rate.append(uniq)

    nov8 = ssm_info["nov_by_scale"][8]
    nov12 = ssm_info["nov_by_scale"][12]
    nov_comb = 0.55 * nov8 + 0.45 * nov12
    peaks = []
    for i in range(2, max(2, total_bars - 2)):
        if nov_comb[i] >= 0.35 and nov_comb[i] >= nov_comb[i - 1] and nov_comb[i] >= nov_comb[i + 1]:
            peaks.append({"measure": i + 1, "score": round(float(nov_comb[i]), 3)})
    peaks.sort(key=lambda x: -x["score"])

    top_lags = sorted(ssm_info["lags"].items(), key=lambda kv: -(kv[1][0] + kv[1][1]))[:6]

    home_tonic = local_keys[0]["tonic"]
    home_dom = (home_tonic + 7) % 12
    med_bar_q = float(np.median([s.get("bar_q", 4.0) for s in stats if s.get("n_notes", 0) > 0] or [4.0]))

    pedals: list[dict[str, Any]] = []
    pedal_tag_by_m: dict[int, str] = {}
    i = 0
    while i < total_bars:
        bpc = stats[i].get("bass_pc")
        if bpc is None:
            i += 1
            continue
        j = i + 1
        while j < total_bars and (stats[j].get("bass_pc") == bpc or stats[j].get("bass_end") == bpc):
            j += 1
        if j - i >= 4:
            is_dom = (bpc == home_dom)
            lbl = f"DOM_PEDAL({_PC_SHARP[bpc]})" if is_dom else f"BASS_PEDAL({_PC_SHARP[bpc]})"
            pedals.append({"start": i + 1, "end": j, "len": j - i, "pc": _PC_SHARP[bpc], "is_home_dom": is_dom})
            pedal_tag_by_m[i + 1] = f"<{lbl}_START>"
            pedal_tag_by_m[j] = f"<{lbl}_END>"
        i = j

    tex_tags_by_m: dict[int, list[str]] = defaultdict(list)
    for i in range(total_bars):
        m = i + 1
        st = stats[i]
        if st.get("bar_q", med_bar_q) >= 1.55 * med_bar_q and st["n_notes"] > 0:
            tex_tags_by_m[m].append(f"<MERGED_2X:{st['bar_q']:.1f}q>")
        if st.get("midbar_shift") and st.get("bar_q", med_bar_q) >= 1.45 * med_bar_q:
            tex_tags_by_m[m].append("<MIDBAR_SHIFT>")
        if i >= 4 and st["n_notes"] > 0:
            prev_d = float(np.mean([stats[k]["density"] for k in range(i - 4, i)]))
            prev_sp = float(np.mean([stats[k]["span"] for k in range(i - 4, i)]))
            if (prev_d > 0.5 and st["density"] >= 1.85 * prev_d and st["density"] >= 4.0) or (st["span"] - prev_sp >= 16 and st["span"] >= 32):
                tex_tags_by_m[m].append("<TEX_JUMP>")
        if st.get("elision_cand"):
            tex_tags_by_m[m].append("<ELISION>")

    bridge_spans: list[tuple[int, int]] = []
    i = 0
    while i < total_bars:
        is_br = (stats[i]["rhythm_tag"] == "16th+" and mod_rate[i] >= 2)
        if is_br:
            j = i + 1
            while j < total_bars and (stats[j]["rhythm_tag"] == "16th+" and mod_rate[j] >= 2):
                j += 1
            if j - i >= 6:
                bridge_spans.append((i + 1, j))
            i = j
        else:
            i += 1

    lines: list[str] = [
        "# NoteLens Musical Form Dossier (v3 · Constant-Shift Pearson TI-SSM)",
        f"total_measures={total_bars} | global_key_est={local_keys[0]['key']} | median_bar_q={med_bar_q:.1f} | strip_text={strip_text_labels}",
        "",
        "## 1. TOP MULTI-SCALE NOVELTY PEAKS (Candidate Section Boundaries)",
        ", ".join(f"m.{p['measure']}({p['score']:.2f})" for p in sorted(peaks[:22], key=lambda x: x["measure"])) or "none",
        "",
        "## 2. PERIODICITY AUTOCORRELATION (Top Lags in Bars: lag -> abs_sim / ti_sim)",
        ", ".join(f"lag={lg}({ab:.2f}/{ti:.2f})" for lg, (ab, ti) in top_lags) or "none",
        "",
        "## 2b. BASS / DOMINANT PEDALS & HIGH-ACTIVITY FIGURATION BRIDGES",
        "Pedals: " + (", ".join(f"m.{p['start']}-{p['end']}({'V ' if p['is_home_dom'] else ''}{p['pc']}, len={p['len']})" for p in pedals) or "none"),
        "Figuration/Modulation Bridges: " + (", ".join(f"m.{a}-{b}" for a, b in bridge_spans) or "none"),
        "",
        "## 3. RECURRENT & TRANSPOSED THEMATIC/TRANSITION SPANS (Constant-Shift Pearson TI-SSM >= 4 bars)",
    ]
    for sp in recurrences:
        sh_txt = "EXACT" if sp["shift_st"] == 0 else f"TRANS({sp['shift_st']:+d}st)"
        lines.append(
            f"  m.{sp['src_start']}-{sp['src_end']}  <=>  m.{sp['dst_start']}-{sp['dst_end']}  "
            f"(len={sp['len']}, {sh_txt}, sim={sp['sim']:.2f})"
        )

    lines += ["", "## 4. BAR-BY-BAR STRUCTURAL STREAM (m | key | mod | bass | rhy | dens | rng | nov | cad | cues)"]
    for i in range(total_bars):
        m = i + 1
        st = stats[i]
        lk = local_keys[i]
        c = cues.get(m, {})
        c_tags = []
        if c.get("left_repeat"): c_tags.append("||:")
        if c.get("right_repeat"): c_tags.append(":||")
        if c.get("double_bar"): c_tags.append("||")
        if c.get("final_bar"): c_tags.append("END")
        if c.get("fermata"): c_tags.append("FERM")
        if c.get("key_change") is not None and m > 1: c_tags.append(f"KS({c['key_change']:+d})")
        if c.get("time_change") and m > 1: c_tags.append(f"TS({c['time_change']})")
        if c.get("words"): c_tags.append("TXT:" + "/".join(c["words"][:2]))
        if m in pedal_tag_by_m: c_tags.append(pedal_tag_by_m[m])
        c_tags.extend(tex_tags_by_m.get(m, []))
        b_txt = _PC_SHARP[st["bass_pc"]] if st["bass_pc"] is not None else "-"
        lines.append(
            f"m.{m:03d} | {lk['key']:9s} | mod={mod_rate[i]} | B={b_txt:2s} | {st['rhythm_tag']:5s} | "
            f"d={st['density']:4.1f} | {st['lo_midi']:2d}-{st['hi_midi']:2d} | nov={nov_comb[i]:.2f} | "
            f"{st['cadence']:4s} | {' '.join(c_tags)}"
        )

    dossier_text = "\n".join(lines) + "\n"
    result = {
        "xml": str(xml_p),
        "total_measures": total_bars,
        "novelty_peaks": peaks[:25],
        "top_lags": [{"lag": lg, "abs": ab, "ti": ti} for lg, (ab, ti) in top_lags],
        "recurrences": recurrences,
        "dossier_chars": len(dossier_text),
    }
    if out_dir is not None:
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        (od / "form_dossier.txt").write_text(dossier_text, encoding="utf-8")
        (od / "form_prompt_rules.md").write_text(FORM_ANALYSIS_PROMPT_RULES, encoding="utf-8")
        (od / "form_features.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def normalize_form_analysis(raw: dict[str, Any] | None, total_measures: int = 0) -> dict[str, Any]:
    """Validate and normalize Agent form_analysis JSON (macro_sections + fine_sections)."""
    src = raw.get("form_analysis") if isinstance(raw, dict) and isinstance(raw.get("form_analysis"), dict) else (raw or {})
    if not isinstance(src, dict):
        return {
            "form_type": "",
            "form_type_zh": "",
            "home_key": "",
            "macro_sections": [],
            "fine_sections": [],
            "rationale": "",
        }

    def _clamp_m(val: Any, default: int = 1) -> int:
        try:
            m = int(val)
        except Exception:
            m = default
        m = max(1, m)
        if total_measures > 0:
            m = min(total_measures, m)
        return m

    def _norm_secs(items: Any) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if not isinstance(items, list):
            return out
        for it in items:
            if not isinstance(it, dict):
                continue
            lbl = str(it.get("label") or it.get("title") or it.get("canonical") or "").strip()
            if not lbl:
                continue
            sm = _clamp_m(it.get("start_measure", it.get("start", 1)), 1)
            em = max(sm, _clamp_m(it.get("end_measure", it.get("end", sm)), sm))
            rec: dict[str, Any] = {
                "start_measure": sm,
                "end_measure": em,
                "label": lbl,
                "canonical": str(it.get("canonical") or lbl).strip(),
                "key": str(it.get("key") or "").strip(),
                "elision_start": bool(it.get("elision_start", False)),
                "elision_end": bool(it.get("elision_end", False)),
                "evidence": str(it.get("evidence") or "").strip(),
            }
            if it.get("notes"):
                rec["notes"] = str(it.get("notes")).strip()
            out.append(rec)
        out.sort(key=lambda x: (x["start_measure"], x["end_measure"]))
        return out

    ft = str(src.get("form_type") or "").strip().lower()
    ft_zh = str(src.get("form_type_zh") or "").strip() or FORM_TYPE_ZH.get(ft, ft)
    return {
        "form_type": ft,
        "form_type_zh": ft_zh,
        "home_key": str(src.get("home_key") or "").strip(),
        "macro_sections": _norm_secs(src.get("macro_sections")),
        "fine_sections": _norm_secs(src.get("fine_sections")),
        "rationale": str(src.get("rationale") or src.get("summary") or "").strip(),
    }
