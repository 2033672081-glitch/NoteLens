"""Desktop Agent CLI & 2-stage handoff prompt builder for Step 6 Harmony Analysis (zero-API mode).

Two-stage workflow for any desktop coding Agent (Antigravity, Claude Code, Cursor, WorkBuddy, etc.):
  Stage 1 (Modulation / Key Ribbon): read compact full-score bar-by-bar summary (`modulation_summary.txt`),
          decide true local-key modulations, run `set-keys` -> automatically re-runs Round 3B + Viterbi
          under the Agent's accurate keys and refreshes `audit_dossier.txt`.
  Stage 2 (Suspicious-Span +/-4 bar Audit): read refreshed `audit_dossier.txt`, fix genuinely wrong chords
          with +/-4 bar context, run `apply` -> writes verified patches back into `harmony.json`.
"""
from __future__ import annotations

import argparse
import bisect
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from app.paths import PROJECT_ROOT
from app.step6_harmony import nct_weighter as nw
from app.step6_harmony.form_features import build_form_dossier
from app.step6_harmony.pipeline import (
    _annotate_measure_positions,
    apply_key_edit,
    apply_patches_to_analysis,
    get_step6_store_dir,
    load_analysis,
    replace_key_segments,
    save_analysis,
    set_commentary_on_analysis,
    set_form_on_analysis,
)
from app.step6_harmony.selective_audit import (
    AUDIT_SYSTEM_PROMPT,
    PC_NAMES,
    build_blind_context_dossier,
    detect_suspicious_spans,
    parse_llm_patch_json,
)
from app.step6_harmony.schema import (
    CANONICAL_FORMAT_PROMPT_SPEC,
    normalize_chord_symbol,
    normalize_harmony_event,
    normalize_quality,
)
from app.step6_harmony.counterpoint_salience import (
    acoustic_fit_score,
    analyze_score_salience_bundle,
    build_sequential_critic_packet,
    merge_multiview_consensus,
)

MODULATION_STAGE_PROMPT = """你是一位古典与浪漫主义音乐理论专家，正在执行 NoteLens 第 6 步「阶段一：全曲局部调性（转调）判定」。
下方给出了全曲每一小节的实音摘要：低音、顶层旋律、主要实音音级分布（PC），以及本地 BACHI 神经网络初步识别的和弦。

请按以下原则划定全曲的局部调性段落（key_segments）：
1. 只划分真正的转调（Modulation，通常持续 >= 4 小节或有明确新调属到主解决/终止式），不要把 1-2 小节的短暂离调（副属/副导，如 V7/V、V7/ii、viio7/vi）拆成独立调性段。
2. 特别注意：
   - 大小调准确区分（同名大小调转换如 C大调 -> C小调、关系大小调如 F大调 -> D小调，看导音与三音、终止式解决目标）。
   - 展开部的五度圈连续模进转调（如 Gm -> Cm -> Fm -> Bbm）应按实际稳定段准确切分。
   - 属调准备段（如主调半终止后的过渡，或新调属持续音出现）应从真正进入新调功能体系的小节切分。
3. 段落必须连续覆盖第 1 小节到最后 1 小节，不要留空缺。
4. 只输出严格 JSON 对象，格式如下：
{"key_segments": [
  {"start_measure": 1, "end_measure": 32, "key_tonic": "F", "key_mode": "major", "reason": "主部F大调呈示"},
  {"start_measure": 33, "end_measure": 64, "key_tonic": "C", "key_mode": "major", "reason": "副部转入属调C大调"}
]}
"""

MODERN_MODULATION_PROMPT = """你是一位现代和声、印象派与爵士流行音乐理论专家，正在执行 NoteLens 第 6 步「现代与综合模式 · 阶段一：调性中心划定」。
下方给出了全曲每一小节的实音摘要：低音、顶层旋律、主要实音音级分布（PC）及初步识别的现代和弦。

请按以下原则划定宏观调性中心段落（key_segments）：
1. 印象派、爵士与流行作品常有平行七/九和弦、调式借用、五声与全音阶游走，不要因为 1–2 小节的色彩离调或平行和弦就频繁切碎调性。
2. 按明显的调性中心稳定段切分（key_mode 填 major 或 minor，对应主音的大调/利底亚/混合利底亚记 major，小调/多利亚/弗里吉亚记 minor）。
3. 段落连续覆盖第 1 小节到最后 1 小节，只输出严格 JSON：
{"key_segments": [
  {"start_measure": 1, "end_measure": 18, "key_tonic": "E", "key_mode": "major", "reason": "E大调主音持续与色彩交替"}
]}
"""

MODERN_AUDIT_SYSTEM_PROMPT = """你是一位现代和声、印象派（德彪西/拉威尔）与爵士流行音乐理论专家，正在复核 NoteLens 第 6 步「现代与综合模式」的疑难和声片段。
每个 CASE 提供前后 ±4 小节实音语境（低音 BASS、高音 SOP、实音分布 PC 与当前预测）。

【第一优先：切分位置与纯音阶场判定】
1. 琶音上行与高音区延伸不切碎：强拍低音打出根音后，随后半拍高音区展开该和弦的 7/9/11/13 音属于同一和弦延续，不拆出伪和弦。
2. 往复摇摆型固定音型（Ostinato）不逐半拍乱切；只在结构拍位标出主导和声（如 D5、C#5）。
3. 连续多小节纯五声音阶瀑布或「高音固定四音阶 + 低音自然音阶单声部旋律」段落，应标为纯音阶色彩场（如「[F#大调五声音阶]」「[A四音阶 / E大调]」），不要在后半段硬凑三和弦；若存在深低音持续开放五度支柱（如 E2-B2）则按正常和弦（E5）标注。

【第二优先：清晰完整的单一现代和弦记法（禁止晦涩缩写与多余复和弦拆分）】
1. 必须使用完整易懂的单一根音现代和弦记法（禁用 Δ、ø、°、alt，避免不必要的 + 复和弦拆分）：
   - 大七/九/十三：Emaj7、Emaj9、Emaj13、Bmaj13(#11)、E6/9、Eadd9
   - 小七/九/十一/十三：C#m7、C#m9、C#m11、C#m13、C#m(maj7)
   - 属七及延伸/变化：F#7、F#9、F#13、F#7(#11)、F#7(b9,#11)、D7(#9)、F#7(b13)
     * 重要：深低音上方叠三全音大三和弦（bV/I，如 F# 上叠 C-E-G）属于单一变化属和弦 F#7(b9,#11)，不要写成 C + F# 或 F#m7(b9,#11)。
   - 半减七与四度声位：C#m7(b5)、A#m9(b5)、Cm11(b5)
     * 重要：缺少大三度（M3）时严禁标为属 7(#11)/9(#11)/7(#9)；含 {1, (b3/9/11), b5, b7} 且无大三度一律标半减类 m7(b5)/m9(b5)/m11(b5)。
   - 挂留、减、增、开放五度：F#sus4、F#9sus4、G#7sus4(b9)/D#、Ddim7、Gaug、C#5、E5
2. 斜线低音（/Bass）规范：
   - 存在低音持续音（Pedal Point）时，段内每一个变化和弦都要统一带 /持续音（如 Amaj7/G#、Emaj9/G#），段尾不要漏写。
   - 中高音区快速分解琶音仅因扫弦顺手先碰到三音或五音时，直接写原位和弦名（如 G#7、D7），不写多余的 /B#、/A。
3. 平行进行（Planing）保持和弦类型一致；不要把印象派琶音里的 9/11/#11/13 音当古典经过音删掉。
4. 只修正确实判错或明显丢失延伸色彩的片段；原判合理的直接跳过。
5. 只输出严格 JSON：
{"patches": [
  {"ev_idx": 12, "root": "F#", "quality": "D7", "bass": "F#", "chord_symbol": "F#9sus4", "reason": "实际实音含F#-B-C#-E-G#且无A#"}
]}
"""


COMMENTARY_STAGE_PROMPT = """你是一位音乐理论分析专家，正在为 NoteLens 第 6 步撰写「三层结构化中文和声解说」（曲式 / 段落导语 / 小节短评）。

【写作准则】
1. 只讲和声思路：和弦进行、低音走向、持续音、转调、大小调交替、离调、借用、半音化与终止式；不写抒情比喻、歌词意象或作曲家生平。
2. 全篇使用平实陈述句，直接写事实与声部运动，不绕弯子，不用夸大形容词。
3. 文中引用级数统一包在花括号里（如 {V7/V}、{It+6}、{I64}、{vii°7/V}），前端会自动渲染为带上下标的标准级数。
4. 段落导语（passages[].intro）交代拍号、调性、该段和声脉络，字数控制在约 60–90 汉字，便于底栏两行完整读完。
5. 小节短评（notes[].text）每条 1–2 句话，只写在有转折、持续音、离调、借用、终止或半音化经过的地方，引用小节写「第 n 小节」。
6. 遇到色彩性或线性声部驱动明显大于传统 T/S/D 功能的片段（如主持续音增六/减七悬置、半音楔形经过、三度色彩对置），在 func_overrides 中标明 "color"（色彩）或 "passing"（经过），不硬套 T/S/D。

只输出严格 JSON：
{
  "form_sections": [
    {"start_measure": 1, "end_measure": 124, "label": "呈示部"}
  ],
  "passages": [
    {"start_measure": 1, "end_measure": 21, "title": "主部主题", "key_summary": "c 小调", "intro": "..."}
  ],
  "notes": [
    {"measure": 20, "end_measure": 21, "text": "第 20 小节出现 {It+6}（Ab–C–F#），第 21 小节直接解决到 {V}（G）形成半终止。"}
  ],
  "func_overrides": [
    {"measure": 20, "end_measure": 20, "func_override": "color"}
  ]
}
"""


MODERN_FULL_SCORE_SYSTEM_PROMPT = """# NoteLens 现代与印象派全曲和声分析规范（结构缩谱 + 去经过音 + 宏微观两阶段直出）

你正在执行 NoteLens 第 6 步「现代与综合模式」全曲和声分析。输入已通过结构缩谱预处理：
- `CORE[...]`：剥离短促经过/助音后的主干和弦音级（按强拍/低音/长音优先排序）；`(nct:...)` 为被分离出的短暂经过音，默认忽略。
- `LH/RH` 中长于半拍的音会附带时值（如 `B5(0.5)`、`C#2(2)`），短促十六分/三十二分音保持紧凑写法；每个小节头提供 `next_m_bass=...`（下一小节第 1 拍低音）用于判断跨小节解决方向。
- `↳ARP↑`：高音区上行琶音延续标记（比前拍低音锚点高 ≥ 9 半音）；若其音级属于前拍和弦的延伸（7/9/11/13），归入前一和弦延续，不拆伪和弦。
- 织体与结构标签：`[PENTATONIC(...)]`（纯五声音阶瀑布）、`[OSTINATO_DIATONIC(...)]`（高音固定四音阶 + 左手自然音阶旋律）、`[PEDAL(X)]`（低音持续音）、`[OPEN_5TH_DRONE(X5)]`（低音长时值开放纯五度支柱）、`[PARALLEL_PLANING(±Nst)]`（平行移位序列）、`<BASS_ANTICIPATION_TO_NEXT_BAR(...)>`（小节后半拍低音延留/先现至下小节低音）、`<HAND_CROSS(...)>`（左手长音大三度越过右手低音跑动）。
- 若同时提供全曲宏观规划 `macro_overview.txt`（或 `macro_map.json`），优先遵循其纯音阶色彩段、持续音段与慢节奏防多写提示。

## 第一优先：精准切分与纯音阶色彩场（WHERE）

1. **琶音延续、往复摇摆与跨小节低音先现不乱切**：`↳ARP↑` 若仍是当前和弦延伸音，合并保留前一和弦；往复摇摆或 `[OPEN_5TH_DRONE(X5)]` 低音长纯五度支柱只在结构拍位标 `X5`（如 `C#5`、`D5`、`E5`），不因上方快速色彩音误标完整三/七和弦；遇到 `<BASS_ANTICIPATION_TO_NEXT_BAR(...)>` 时，该低音属于下一小节的提前铺垫，不单独切出伪新和弦，也不把当前和弦误改写成以该先现音为斜线低音的转位。
2. **连续多小节纯音阶色彩场全程 `is_scale: true`**：
   - 凡 `[PENTATONIC(...)]` 或连续多小节同一五声音阶流动（即使下方踩住单个超低踏板音），每一小节都标 `"[X大调五声音阶]"`（`is_scale: true`），严禁中途改写为静态 `F#6` 或 `C#m11`。
   - 凡 `[OSTINATO_DIATONIC(...)]` 或连续多小节保持同一右手高音 3–4 音固定音型 + 左手单声部/八度自然音阶旋律（即使左手旋律逐小节下行），整段每一小节都保持 `"[X四音阶 / Y大调]"`（`is_scale: true`）。
   - 若小节内存在明确持续的深低音开放纯五度支柱（`[OPEN_5TH_DRONE(X5)]`）或低音和弦落地进行（如 `A2-E3` 下行至 `G#2`/`F#2`），按正常和弦标注，不归为纯音阶。
3. **真实密集变化逐一精准切出**：半小节交替、逐拍平行移动（`[PARALLEL_PLANING]`）与逐半拍三和弦/属七链，在每个真实变化拍位独立标出。跨小节完全未变的和弦无需重复发射。

## 第二优先：清晰完整的单一现代和弦记法（WHAT）

1. **单一现代和弦记法（禁用 `Δ`、`ø`、`°`、`alt`，禁用 `+` 复和弦拆分）**：
   - 大七/九/十三：`Emaj7`、`Emaj9`、`Emaj13`、`Bmaj13(#11)`、`E6/9`、`Eadd9`
   - 小七/九/十一/十三：`C#m7`、`C#m9`、`C#m11`、`F#m6`、`C#m(maj7)`
   - 属七与变化延伸：`G13`、`D9(#11)`、`F#7(b9,#11)`、`D7(#9)`、`G#9`、`F#13`
     * 深低音上叠三全音大三和弦或含 `{b7, b9, #11}`（如 `F#` 上叠 `C-E-G`）一律标为变化属和弦 **`F#7(b9,#11)`**（或 `F#7(b9,#9,#11)`），**严禁写成 `F#m7(b9,#11)` 或 `C + F#`**。
   - 半减七与四度声位：`C#m7(b5)`、`A#m9(b5)`、`Cm11(b5)`
     * **大三度门槛**：缺少大三度（M3）时严禁标为属 `7(#11)/9(#11)/7(#9)`，含 `{1, (b3/9/11), b5, b7}` 且无 M3 一律标半减类。
   - 挂留、减、增、开放五度：`G#7sus4(b9)/D#`、`F#9sus4`、`Ddim7`、`Gaug`、`C#5`、`D5`、`E5`。
   - **跨小节解决与双手交错判定**：
     * 结合 `next_m_bass` 检查小节末尾的属功能挂留（如低音为五音、含四度挂留且解决到下小节四度上行/五度下行根音，记为 `X7sus4(b9)/5音`）以及平行模进链中的半减/延伸一致性。
     * 遇到 `<HAND_CROSS(LH_long_M3=X-Y over RH_low=Z)>` 时，结合前后乐句与 `next_m_bass` 区分两种织体：若该序列顺接进入同根音属七链（如末和弦低音直接承接下小节属和弦），以低音 `Z` 为根音记属十三（`Z13`）；若左手高音区长时值大三度 `X-Y` 主导利底亚色彩、右手下方跑动为其 `{9,#11,13,M7}`，则以左手大三度低音 `X` 为根音记 `Xmaj13(#11)`。
   - **快速循环三和弦加半音装饰音**：当主声部清晰构成平行循环小/大三和弦（如 `[PARALLEL_PLANING(-3st)]` 的 `Cm → Am → F#m → Ebm`），而伴随声部只是短促半音/助音扫过时，直接标主干三和弦，不强拼繁杂半减延伸和弦。
    - **多声部管弦乐 / 慢速复调防多写与变音敏感法则**：
      * **单声部挂留合并（`<SUS_RESOLVE>`）**：当出现 `<SUS_RESOLVE(X->Y)>`（低音不变，上方延留音 `~X` 下行 1–2 半音解决到三音或根音，如 4→3 的 `Bb->A`、`C->B`、`F->E`、`D->C#` 或 9→8 的 `G->F`）时，属于同一和弦的装饰性挂留延迟，**合并为一个目标解决和弦**（直接标 `F`、`G7`、`C`、`A7`、`F/C`，严禁拆成 `Xsus4 -> X` 两段，也不要把 `I64` 上的 9→8 挂留误拆成 `iii7 -> I64`；仅当大七度延迟进入 `Imaj7 -> I` 持续 ≥1 拍形成清晰色彩变换时才分标）。
      * **长低音持续音防过度细分（`[LONG_PEDAL(X, Nbars)]`）与经过低音合并（`<BASS_WALK_UNDER_HELD>`）**：持续低音段内，勿把内声部抒情线性经过音拆成每半拍/每拍往返跳动的花饰和弦（如避免 1 拍高频反复切 `V7 <-> I64`）；遇到 `<BASS_WALK_UNDER_HELD>`（上方持续长音保持同一和弦骨架、仅低音逐拍级进经过）或同和弦弱拍 1 拍过渡转位（如 `b3` 已是 `F`，`b4` 仅短暂低音经过 `F/A` 接弱起）时，保持当前和弦延续不额外拆分。
      * **无三音严格按实音标挂留/开放五度**：当一个和弦完全缺少三音（实音中既无大三度也无小三度）却包含纯四度（P4）与七度（b7）时（如 `{D, G, A, C}` 无 `F`/`F#`），**必须严格标为 `sus4` / `7sus4`（如 `D7sus4`）**，严禁脑补不存在的小三度标成 `m7`；同理强拍已构成清晰完整上方三和弦叠在低音上（如 `C` 低音上完整 `D-F-A`）应按强拍标 `Dm/C`（`Dm7/C`），不被后半拍单个声部经过音覆盖。
      * **原谱变音与增/减/半减识别**：多轨切片已保留真实记谱拼写（`Eb/Ab/Cb/E#/F#`）与延留标记 `~`、长音时值 `X(dur)`。遇到清晰升五音（如 `Eb-G-B`、`F-A-C#`、`A-C#-E#`、`F#-A#-D`）务必识别为增和弦（`Ebaug`、`Faug`、`Aaug`、`F#aug7`）；遇到 `{1, b3, b5, b7, (9)}`（如 `F-Ab-Cb-Eb-G`）务必识别为半减类（`Fm9(b5)`），不要草率抹平为普通大小三或大九和弦。
    - **古典/浪漫多声部调性功能归属准则（避免爵士思维误判功能根音）**：
      * **离调（Tonicization）vs. 转调（Modulation）严格小节与终止界定**：
        - **1–2 小节（或无新调独立终止确认）一律判为离调**：保持当前 `local_key` 不变，用副属/副导级数（`V7/V`、`V65/iv`、`vii°7/ii` 等）标记，严禁切出 1–2 小节短调段。
        - **3 小节左右灰色区间**：若仅为五度圈/半音模进链中的一环且未在新调形成终止或站稳，仍归离调/副属模进链，不频繁切调。
        - **真正转调门槛（满足其一即可切换 `local_key`）**：① 新调持续 ≥ 4 小节且功能稳定；② 出现新调明确终止式（如新调 `Cad64–V7–I` 正格终止、新调半终止）或 ≥ 4 小节新调属持续音引出新段落。切换点落在共同和弦或新调属功能正式接管处。
      * **实音无根不脑补属九**：当实音构成完整减七（如导减七 `viio7`）或半减七（如副导半减七 `viiø7`）且谱面不含对应属根音时，直接按实音标 `Xdim7` / `Xm7(b5)`，不要凭空脑补不存在的属根标成无根属七降九或属九转位。
      * **同音异名功能择优（按调性级数与声部进行方向）**：① 从主和弦第一转位（`I6`）降三音半音下行走向重属（`V7/V`）时，优先标同主音小六和弦 `i6(add6)`（如主三降三音带六音，体现平滑声部变体），而非同音异名的下属/二级半减七；② 低音半音上行紧接副导减七时，优先标半减七 `viiø65`（而非小六和弦）；③ 同一低音延续前拍小三和弦（如 `iii6`）并在弱拍加七音走向主和弦时，保持同一根音标小七转位（`iii65`），不突兀改根成大六和弦。
      * **属持续音功能重心**：在长期属持续音（`[LONG_PEDAL]`）上，优先按调性主干功能（`Cad64` 主四六、`V` 属七/属九、`ct°7` 共同音减七、`viio7/V`）归属根音——当属低音上方长音支柱构成主和弦四六而高音仅有下行六音经过/倚音时标 `I64`（而非 `vi42`）；当属低音上方呈现省略三音的属九骨架并顺接导音进入属七时标属九无三音（而非小三和弦）；当持续低音上出现双挂留二/四度时优先以持续音为根音标 `sus4(add2)`。
      * **平行乐句一致性与 OMR 变音冲突自愈**：充分利用 `[PARALLEL: m.X]` 与 `[SEQ: m.X (±Nst)]` 保持再现/模进乐句的和声一致性；遇到 `<ACC_CONFLICT(X/Y)>`、`<BAR_ACC_CONFLICT>`、`<CROSS_BAR_ACC_DROP>`（附 `<OMR_REPAIRED_B1>` 候选）时，结合调性导音、声部进行与平行乐句还原真实和声，不被单个 OMR 误识临时记号带偏。
      * **确定性对位、持续音与声学显着度标签**：多声部切片附带声学色度 `TOP3` 候选、变化率 `nov` 与横向 `[VOICE-LEADING]` 分声部线条，并自动检出 `<APP_RESOLVED_CHORD(b1->X)>`（第 1 拍倚音解决目标和弦，直接标 `X` 且不把第 2 拍解决拆成多余事件）、`<PEDAL_SUS_ADD2(Psus4(add2))>`（持续音上带持续五度且无三音的二四度挂留）、`<PEDAL_CT_DIM(Pdim7)>`（持续音上共同音减七）、`<UPPER_TRIAD_OVER_CHROM_BASS>`（变音低音上清晰重音大三和弦）、`<MEL_ARPEG>`（高声部清晰三和弦分解）、`<PC_VANISHED_AT_B1>`（小节线处原和弦根音彻底消失）、`[NO_3RD]`（全小节无三音优先标 `7(no3)`/`sus4`）与 `[UNISON_ONLY]`（单音齐奏按平行乐句对齐）。
2. **斜线低音（`/Bass`）精准规范**：
   - 存在 `[PEDAL(X)]` 或低音持续音时，段内每个变化和弦统一带 `/持续音`（直到持续音真正结束）。
   - 强拍低音区（约 C3 以下）明确转位低音如实写出；中高音区分解琶音/震音顺手碰到三音或五音时不写多余 `/Bass`。

## 输出格式（仅输出严格合法 JSON，不含上下文小节）

```json
{
  "events": [
    {"measure": 1, "beat": 1.0, "chord_symbol": "Emaj9", "is_scale": false},
    {"measure": 1, "beat": 3.0, "chord_symbol": "Amaj7", "is_scale": false},
    {"measure": 19, "beat": 1.0, "chord_symbol": "[A四音阶 / E大调]", "is_scale": true}
  ]
}
```
"""


def get_stage2_prompt_for_style(style: str | None) -> str:
    s = str(style or "classical").strip().lower()
    if s in ("classical", "romantic"):
        return AUDIT_SYSTEM_PROMPT
    return f"{MODERN_FULL_SCORE_SYSTEM_PROMPT.rstrip()}\n\n{CANONICAL_FORMAT_PROMPT_SPEC}\n"


def get_patch_audit_prompt_for_style(style: str | None) -> str:
    """Prompt strictly matching the CASE-based +/-4 bar patch dossier format (`{"patches": [...]}`)."""
    s = str(style or "classical").strip().lower()
    return AUDIT_SYSTEM_PROMPT if s in ("classical", "romantic") else MODERN_AUDIT_SYSTEM_PROMPT


def write_modulation_summary_file(analysis: dict[str, Any]) -> tuple[Path, str]:
    """Export a compact bar-by-bar concert-pitch summary for Stage-1 full-score modulation review."""
    aid = str(analysis["analysis_id"])
    xml_p = Path(str(analysis.get("xml_path") or ""))
    meta = analysis.get("score_meta") or {}
    measures = meta.get("measures") or []
    events = analysis.get("events") or []

    w_notes: list[nw.WeightedNote] = []
    if xml_p.is_file():
        w_notes, _ = nw.extract_weighted_notes(xml_p)
        w_notes.sort(key=lambda x: x.onset_qb)
    onsets = [n.onset_qb for n in w_notes]

    lines: list[str] = [
        f"=== NoteLens 全曲逐小节实音摘要（阶段一：定调与转调）===",
        f"作品: {analysis.get('source_label', aid)} | 轨数: {meta.get('parts_count', 0)} | "
        f"小节数: {len(measures)} | 谱面初始调号推断: {meta.get('initial_key_name', 'C major')}",
        "",
        "--- 当前离线算法初判调性段（供对照修正） ---",
    ]
    for s_idx, seg in enumerate(analysis.get("key_segments") or []):
        lines.append(
            f"  seg {s_idx}: m.{seg.get('start_measure')}–m.{seg.get('end_measure')} -> {seg.get('local_key')}"
        )
    lines.append("")
    lines.append("--- 全曲逐小节压缩摘要（m.N | 当前调 | 低音 | 高音 | 主要PC | BACHI和弦） ---")

    for m in measures:
        mi = int(m["index"])
        b0 = float(m["onset_qb"])
        b1 = b0 + float(m["dur_qb"])
        hi = bisect.bisect_right(onsets, b1 + 1e-4)
        lo = bisect.bisect_left(onsets, b0 - 16.0)
        ms = [n for n in w_notes[lo:hi] if n.offset_qb > b0 + 1e-4 and n.onset_qb < b1 - 1e-4]

        m_evs = [
            e for e in events
            if e["offset_qb"] > b0 + 0.05 and e["onset_qb"] < b1 - 0.05 and e.get("root_pc") is not None
        ]
        k_lbl = m_evs[0].get("local_key", "?") if m_evs else "?"
        ch_str = " -> ".join(
            f"{e.get('chord_symbol', '')}({e.get('roman', '')})" for e in m_evs
        ) or "-"

        if not ms:
            lines.append(f"m.{mi:3d} | {k_lbl:9s} | REST | CHORD={ch_str}")
            continue

        low = min(ms, key=lambda x: x.midi)
        high = max(ms, key=lambda x: x.midi)
        prof = nw.weighted_pc_profile(w_notes, b0, b1, step=0.5)
        pstr = " ".join(f"{PC_NAMES[k]}:{v:.0f}" for k, v in sorted(prof.items(), key=lambda x: -x[1])[:4])
        lines.append(
            f"m.{mi:3d} | {k_lbl:9s} | B={PC_NAMES[low.pc]}{low.midi // 12 - 1:<2d} "
            f"S={PC_NAMES[high.pc]}{high.midi // 12 - 1:<2d} | PC=({pstr}) | CHORD={ch_str}"
        )

    summary_body = "\n".join(lines)
    out_dir = get_step6_store_dir() / Path(aid).name
    out_dir.mkdir(parents=True, exist_ok=True)
    mod_path = out_dir / "modulation_summary.txt"
    is_classical = str(analysis.get("style") or "classical").strip().lower() in ("classical", "romantic")
    stage1_prompt = MODULATION_STAGE_PROMPT if is_classical else MODERN_MODULATION_PROMPT
    mod_path.write_text(f"{stage1_prompt}\n\n{summary_body}\n", encoding="utf-8")
    return mod_path, summary_body


def write_audit_dossier_file(analysis: dict[str, Any]) -> tuple[Path, str]:
    """Write the Stage-2 +/-4 bar suspicious-span review dossier + key summary to the analysis folder."""
    aid = str(analysis["analysis_id"])
    xml_p = Path(str(analysis.get("xml_path") or ""))
    events = analysis.get("events") or []
    flagged = analysis.get("suspicious_spans") or []
    if not flagged and events and xml_p.is_file():
        flagged = detect_suspicious_spans(events, xml_p, max_ratio=0.12)

    if flagged and xml_p.is_file():
        body = build_blind_context_dossier(events, xml_p, flagged, ctx_bars=4)
    else:
        lines = [
            f"=== NoteLens 和声全文摘要（{analysis.get('source_label', aid)}，共 {len(events)} 个和弦） ===",
            "未自动检出高风险疑难片段；如需人工或 Agent 复查调性或个别和弦，可参考下方事件清单：",
        ]
        for idx, e in enumerate(events[:80]):
            lines.append(
                f"  #{idx:3d} m.{e.get('measure_index', '?')} b{e.get('beat_in_measure', 1)} "
                f"[{e.get('onset_qb', 0):.1f}-{e.get('offset_qb', 0):.1f}] "
                f"key={e.get('local_key', '')} | {e.get('roman', '')} ({e.get('chord_symbol', '')})"
            )
        body = "\n".join(lines)

    key_lines = ["=== 当前局部调性长条（key_segments） ==="]
    for s_idx, seg in enumerate(analysis.get("key_segments") or []):
        key_lines.append(
            f"  seg_index={s_idx}: m.{seg.get('start_measure')}–m.{seg.get('end_measure')} "
            f"[{seg.get('start_qb', 0):.1f}-{seg.get('end_qb', 0):.1f}] -> {seg.get('local_key')}"
        )

    full_dossier = "\n".join(key_lines) + "\n\n" + body
    out_dir = get_step6_store_dir() / Path(aid).name
    out_dir.mkdir(parents=True, exist_ok=True)
    dossier_path = out_dir / "audit_dossier.txt"
    sys_prompt = get_patch_audit_prompt_for_style(analysis.get("style"))
    dossier_path.write_text(
        f"{sys_prompt}\n\n{full_dossier}\n",
        encoding="utf-8",
    )
    return dossier_path, full_dossier


def write_form_dossier_files(analysis: dict[str, Any]) -> tuple[Path, Path]:
    """Export deterministic constant-shift Pearson TI-SSM form_dossier.txt & form_prompt_rules.md."""
    aid = str(analysis["analysis_id"])
    xml_p = Path(str(analysis.get("xml_path") or ""))
    out_dir = get_step6_store_dir() / Path(aid).name / "form_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    dossier_p = out_dir / "form_dossier.txt"
    rules_p = out_dir / "form_prompt_rules.md"
    if xml_p.is_file():
        build_form_dossier(xml_p, strip_text_labels=False, out_dir=out_dir)
    else:
        from app.step6_harmony.form_features import FORM_ANALYSIS_PROMPT_RULES
        if not dossier_p.is_file():
            dossier_p.write_text("# NoteLens Musical Form Dossier (XML unavailable)\n", encoding="utf-8")
        rules_p.write_text(FORM_ANALYSIS_PROMPT_RULES, encoding="utf-8")
    return dossier_p, rules_p


def apply_form_file_to_analysis(analysis_id: str, form_file: Path) -> dict[str, Any]:
    """Attach independent musical form JSON (macro + fine) to harmony.json and refresh Stage-3 commentary dossier."""
    data = load_analysis(analysis_id)
    if not data:
        raise FileNotFoundError(f"和声分析记录不存在: {analysis_id}")
    parsed = json.loads(form_file.read_text(encoding="utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError("form JSON 必须为对象")
    updated = set_form_on_analysis(data, parsed)
    save_analysis(updated)
    # Refresh commentary_dossier.txt so Stage 3 immediately sees the locked form structure
    write_commentary_context_file(updated)
    fa = updated.get("form_analysis") or {}
    return {
        "analysis_id": analysis_id,
        "form_type": fa.get("form_type", ""),
        "form_type_zh": fa.get("form_type_zh", ""),
        "macro_sections": len(fa.get("macro_sections") or []),
        "fine_sections": len(fa.get("fine_sections") or []),
    }


def write_commentary_context_file(analysis: dict[str, Any]) -> tuple[Path, str]:
    """Export compact bar-by-bar chord & key timeline with COMMENTARY_STAGE_PROMPT."""
    aid = str(analysis["analysis_id"])
    meta = analysis.get("score_meta") or {}
    measures = meta.get("measures") or []
    events = analysis.get("events") or []
    segs = analysis.get("key_segments") or []

    lines: list[str] = [
        f"=== NoteLens 核定后和声脉络摘要（阶段三：三层中文和声解说生成）===",
        f"作品: {analysis.get('source_label', aid)} | 轨数: {meta.get('parts_count', 0)} | 小节数: {len(measures)}",
        "",
    ]
    fa = analysis.get("form_analysis") or {}
    if fa.get("macro_sections") or fa.get("fine_sections"):
        ft_txt = fa.get("form_type_zh") or fa.get("form_type") or ""
        lines.append(f"--- 已锁定的独立曲式结构（{ft_txt} · 阶段三请直接沿用以下宏观与细粒度边界撰写段落导语）---")
        for s in (fa.get("macro_sections") or []):
            k_part = f" | 调性: {s['key']}" if s.get("key") else ""
            lines.append(f"  [宏观] m.{s['start_measure']}–m.{s['end_measure']}: {s['label']}{k_part}")
        for s in (fa.get("fine_sections") or []):
            k_part = f" | 调性: {s['key']}" if s.get("key") else ""
            lines.append(f"  [细粒] m.{s['start_measure']}–m.{s['end_measure']}: {s['label']} ({s.get('canonical','')}){k_part}")
        lines.append("")
    lines.append("--- 局部调性段 ---")
    for s in segs:
        lines.append(f"  m.{s.get('start_measure')}–m.{s.get('end_measure')}: {s.get('local_key')}")
    lines.append("")
    lines.append("--- 逐小节核定和弦（m.N | 调性 | 拍位:级数(和弦名)）---")

    by_m: dict[int, list[dict[str, Any]]] = {}
    for ev in events:
        mi = int(ev.get("measure_index") or 0)
        if mi > 0:
            by_m.setdefault(mi, []).append(ev)

    for m in measures:
        mi = int(m["index"])
        m_evs = by_m.get(mi) or []
        if not m_evs:
            lines.append(f"m.{mi:3d} | -")
            continue
        k_lbl = m_evs[0].get("local_key", "")
        parts_s = []
        for e in m_evs:
            fo = f"[{e['func_override']}]" if e.get("func_override") else ""
            parts_s.append(f"b{e.get('beat_in_measure', 1):g}:{e.get('roman', '')}({e.get('chord_symbol', '')}){fo}")
        lines.append(f"m.{mi:3d} | {k_lbl:9s} | " + " -> ".join(parts_s))

    body = "\n".join(lines)
    out_dir = get_step6_store_dir() / Path(aid).name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / "commentary_dossier.txt"
    out_p.write_text(f"{COMMENTARY_STAGE_PROMPT}\n\n{body}\n", encoding="utf-8")
    return out_p, body


def apply_commentary_file_to_analysis(analysis_id: str, commentary_file: Path, *, auto_report: bool = True) -> dict[str, Any]:
    """Stage 3 CLI: attach 3-layer harmonic commentary (and optional func_overrides) to harmony.json,
    and automatically export the integrated Harmony & Form report (HTML / Markdown / PDF)."""
    data = load_analysis(analysis_id)
    if not data:
        raise FileNotFoundError(f"和声分析记录不存在: {analysis_id}")
    parsed = json.loads(commentary_file.read_text(encoding="utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError("commentary JSON 必须为对象")
    updated = set_commentary_on_analysis(data, parsed)
    report_meta: dict[str, Any] = {}
    if auto_report:
        try:
            from app.step6_harmony.report_exporter import export_step6_analysis_report
            report_meta = export_step6_analysis_report(updated, build_pdf=True)
            updated["report_meta"] = report_meta
        except Exception:
            report_meta = {}
    save_analysis(updated)
    comm = updated.get("commentary") or {}
    return {
        "analysis_id": analysis_id,
        "form_sections": len(comm.get("form_sections") or []),
        "passages": len(comm.get("passages") or []),
        "notes": len(comm.get("notes") or []),
        "report_html": report_meta.get("html_path", ""),
        "report_pdf": report_meta.get("pdf_path", ""),
    }


_MOD_PC_MAP = {
    "C": 0, "B#": 0, "Dbb": 0,
    "C#": 1, "Db": 1, "B##": 1,
    "D": 2, "C##": 2, "Ebb": 2,
    "D#": 3, "Eb": 3, "Fbb": 3,
    "E": 4, "Fb": 4, "D##": 4,
    "F": 5, "E#": 5, "Gbb": 5,
    "F#": 6, "Gb": 6, "E##": 6,
    "G": 7, "F##": 7, "Abb": 7,
    "G#": 8, "Ab": 8,
    "A": 9, "G##": 9, "Bbb": 9,
    "A#": 10, "Bb": 10, "Cbb": 10,
    "B": 11, "Cb": 11, "A##": 11,
}
_MOD_STEP = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_MOD_PC_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_MOD_PC_FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
_MOD_FIFTHS_KEY = {
    -7: "Cb", -6: "Gb", -5: "Db", -4: "Ab", -3: "Eb", -2: "Bb", -1: "F",
    0: "C", 1: "G", 2: "D", 3: "A", 4: "E", 5: "B", 6: "F#", 7: "C#",
}
_MOD_DEG_MAJ = {0: "I", 1: "bII", 2: "II", 3: "bIII", 4: "III", 5: "IV", 6: "#IV", 7: "V", 8: "bVI", 9: "VI", 10: "bVII", 11: "VII"}
_MOD_DEG_MIN = {0: "I", 1: "bII", 2: "II", 3: "III", 4: "#III", 5: "IV", 6: "#IV", 7: "V", 8: "VI", 9: "#VI", 10: "VII", 11: "#VII"}


def _parse_modern_symbol_basic(sym: str) -> dict[str, Any] | None:
    s = str(sym or "").strip()
    if not s or s.startswith("["):
        return None
    s_clean = s.replace("♯", "#").replace("♭", "b").replace("ø", "m7b5").replace("°", "dim").replace("Δ", "maj")
    bass_pc = None
    if "/" in s_clean:
        head, bpart = s_clean.rsplit("/", 1)
        bm = re.match(r"^([A-G](?:##|bb|#|b)?)", bpart.strip())
        if bm and bm.group(1) in _MOD_PC_MAP:
            bass_pc = _MOD_PC_MAP[bm.group(1)]
            s_clean = head.strip()
    m = re.match(r"^([A-G](?:##|bb|#|b)?)(.*)$", s_clean)
    if not m or m.group(1) not in _MOD_PC_MAP:
        return None
    root_pc = _MOD_PC_MAP[m.group(1)]
    tail = m.group(2).strip()
    if bass_pc is None:
        bass_pc = root_pc
    t_low = tail.lower()
    if tail == "5":
        fam = "5"
    elif any(k in t_low for k in ("m7b5", "m7(b5)", "m9b5", "m9(b5)", "m11b5", "m11(b5)", "hdim")):
        fam = "hdim7"
    elif "dim7" in t_low:
        fam = "dim7"
    elif "dim" in t_low:
        fam = "dim"
    elif "sus4" in t_low or "4-7" in t_low:
        fam = "sus4"
    elif "maj" in t_low:
        fam = "m(maj7)" if re.match(r"^m(?:in)?(?:\(?maj)", t_low) else "maj7"
    elif re.match(r"^m(?![a-z])", tail) or t_low.startswith("min"):
        fam = "m7" if any(x in t_low for x in ("7", "9", "11", "13")) else "m"
    elif any(x in t_low for x in ("7", "9", "11", "13")):
        fam = "7"
    elif "aug" in t_low or "+" in tail:
        fam = "aug"
    else:
        fam = "M"
    return {"root_pc": root_pc, "bass_pc": bass_pc, "fam": fam}


def write_modern_full_score_slices(
    analysis: dict[str, Any],
    *,
    chunk_bars: int = 12,
    ctx_bars: int = 3,
) -> tuple[Path, list[dict[str, Any]]]:
    """Export overlapping short-window (~12-bar) structural-reduction slices (with NCT stripping,
    arpeggio compression `↳ARP↑`, and acoustic texture tags) + a full-score `macro_overview.txt`
    for 2-stage macro-to-micro modern Agent generation."""
    aid = str(analysis["analysis_id"])
    xml_p = Path(str(analysis.get("xml_path") or ""))
    meta = analysis.get("score_meta") or {}
    measures = meta.get("measures") or []
    parts_count = int(meta.get("parts_count") or 1)

    out_dir = get_step6_store_dir() / Path(aid).name / "modern_slices"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("slice_*.txt"):
        try:
            old.unlink()
        except OSError:
            pass

    rules_path = out_dir / "modern_prompt_rules.md"
    rules_path.write_text(MODERN_FULL_SCORE_SYSTEM_PROMPT.strip() + "\n", encoding="utf-8")

    if not xml_p.is_file() or not measures:
        return rules_path, []

    m_by_idx = {int(m["index"]): m for m in measures}
    m_indices = sorted(m_by_idx.keys())
    bar_lines: dict[int, str] = {}
    compact_lines: dict[int, str] = {}
    pent_maj = {0, 2, 4, 7, 9}
    diat_maj = {0, 2, 4, 5, 7, 9, 11}

    w_notes_all, _ = nw.extract_weighted_notes(xml_p)
    nct_lookup = {(round(wn.onset_qb, 3), wn.midi): wn.nct_tag for wn in w_notes_all}

    if parts_count == 1:
        root = ET.parse(xml_p).getroot()
        part = root.find("part")
        divs = 1
        cur_fifths = 0
        cur_ts = "4/4"
        parsed_bars: list[dict[str, Any]] = []
        if part is not None:
            for idx_pos, m_el in enumerate(part.findall("measure"), start=1):
                try:
                    mnum = int(re.sub(r"[^\d]", "", m_el.get("number") or "") or idx_pos)
                except ValueError:
                    mnum = idx_pos
                if mnum not in m_by_idx and idx_pos in m_by_idx:
                    mnum = idx_pos
                if mnum not in m_by_idx:
                    continue
                m_on = float(m_by_idx[mnum]["onset_qb"])
                m_dur = float(m_by_idx[mnum]["dur_qb"])
                attr = m_el.find("attributes")
                if attr is not None:
                    if attr.find("divisions") is not None and attr.find("divisions").text:
                        divs = max(1, int(float(attr.find("divisions").text)))
                    k_el = attr.find("key")
                    if k_el is not None and k_el.find("fifths") is not None and k_el.find("fifths").text:
                        cur_fifths = int(k_el.find("fifths").text)
                    t_el = attr.find("time")
                    if t_el is not None and t_el.find("beats") is not None and t_el.find("beat-type") is not None:
                        cur_ts = f"{t_el.find('beats').text}/{t_el.find('beat-type').text}"

                cur = 0
                last_on = 0
                pedals: list[tuple[float, str]] = []
                notes: list[dict[str, Any]] = []
                for el in m_el:
                    if el.tag == "backup":
                        d_el = el.find("duration")
                        if d_el is not None and d_el.text:
                            cur -= int(float(d_el.text))
                    elif el.tag == "forward":
                        d_el = el.find("duration")
                        if d_el is not None and d_el.text:
                            cur += int(float(d_el.text))
                    elif el.tag == "direction":
                        for ped in el.iter("pedal"):
                            pedals.append((round(cur / divs + 1.0, 2), ped.get("type", "")))
                    elif el.tag == "note":
                        if el.find("grace") is not None:
                            continue
                        is_chord = el.find("chord") is not None
                        d_el = el.find("duration")
                        dur = int(float(d_el.text)) if (d_el is not None and d_el.text) else 0
                        on = last_on if is_chord else cur
                        if not is_chord:
                            last_on = cur
                            cur += dur
                        if el.find("rest") is not None:
                            continue
                        p_el = el.find("pitch")
                        if p_el is None:
                            continue
                        st = (p_el.findtext("step") or "C").upper()
                        alt = int(float(p_el.findtext("alter") or 0))
                        octv = int(p_el.findtext("octave") or 4)
                        midi = (octv + 1) * 12 + _MOD_STEP.get(st, 0) + alt
                        acc = {-2: "bb", -1: "b", 0: "", 1: "#", 2: "##"}.get(alt, "")
                        staff = el.findtext("staff") or "1"
                        on_q = on / divs
                        tie_start = any((t_el.get("type") or "").lower() == "start" for t_el in el.findall("tie"))
                        notes.append({
                            "on": on_q, "dur": dur / divs, "staff": staff,
                            "midi": midi, "pc": midi % 12, "sp": f"{st}{acc}{octv}",
                            "pc_sp": f"{st}{acc}", "tie_start": tie_start,
                            "nct": nct_lookup.get((round(m_on + on_q, 3), midi), "CT"),
                        })
                parsed_bars.append({
                    "mnum": mnum, "m_dur": m_dur, "fifths": cur_fifths,
                    "ts": cur_ts, "pedals": pedals, "notes": notes,
                })

        # Precompute beat-1 bass per bar for cross-bar resolution lookahead & bass anticipation
        first_bass_by_m: dict[int, dict[str, Any] | None] = {}
        for pb in parsed_bars:
            b1_ns = [n for n in pb["notes"] if n["on"] < 0.5]
            first_bass_by_m[pb["mnum"]] = min(b1_ns, key=lambda x: x["midi"]) if b1_ns else (
                min(pb["notes"], key=lambda x: x["midi"]) if pb["notes"] else None
            )

        def _fmt_dur_note(n: dict[str, Any]) -> str:
            return f"{n['sp']}({n['dur']:.2g})" if n["dur"] >= 0.45 else n["sp"]

        for bar_i, pb in enumerate(parsed_bars):
            mnum = pb["mnum"]
            m_dur = pb["m_dur"]
            cur_fifths = pb["fifths"]
            cur_ts = pb["ts"]
            pedals = pb["pedals"]
            notes = pb["notes"]
            next_pb = parsed_bars[bar_i + 1] if bar_i + 1 < len(parsed_bars) else None
            next_bass = first_bass_by_m.get(next_pb["mnum"]) if next_pb else None
            b1_bass = first_bass_by_m.get(mnum)

            pc_lut = _MOD_PC_SHARP if cur_fifths >= 0 else _MOD_PC_FLAT
            tex_tags: list[str] = []
            if notes:
                low_all = min(notes, key=lambda x: x["midi"])
                low_sust_ns = [n for n in notes if n["midi"] <= 55 and n["dur"] >= 1.5]
                low_sust = {n["pc"] for n in low_sust_ns if n["midi"] <= 52}
                # Mechanism 2: Open-5th bass drone detector (e.g., sustained C#2-G#2 or E2-B2 without 3rd)
                if len(low_sust_ns) >= 2:
                    ls_pcs = {n["pc"] for n in low_sust_ns}
                    if len(ls_pcs) == 2:
                        lo_n = min(low_sust_ns, key=lambda x: x["midi"])
                        hi_pc = next(p for p in ls_pcs if p != lo_n["pc"])
                        if (hi_pc - lo_n["pc"]) % 12 == 7:
                            # Confirm no bass-register 3rd (midi <= 55) contradicting open-5th drone
                            bass_pcs = {n["pc"] for n in notes if n["midi"] <= 55 and n["dur"] >= 0.45}
                            if ((lo_n["pc"] + 3) % 12) not in bass_pcs and ((lo_n["pc"] + 4) % 12) not in bass_pcs:
                                max_d = max(n["dur"] for n in low_sust_ns)
                                tex_tags.append(f"OPEN_5TH_DRONE({lo_n['pc_sp']}5,dur={max_d:.2g})")

                non_ped = [n for n in notes if not (n["midi"] <= max(36, low_all["midi"] + 2) and (n["dur"] >= 1.0 or n["midi"] <= 32) and low_all["midi"] <= 48)] or notes
                pcs_set = {n["pc"] for n in non_ped}
                avg_d = sum(n["dur"] for n in non_ped) / max(1, len(non_ped))
                if len(low_sust) < 2 and 4 <= len(pcs_set) <= 5 and avg_d <= 0.30 and len(non_ped) >= 14:
                    for tpc in range(12):
                        if {(p - tpc) % 12 for p in pcs_set}.issubset(pent_maj):
                            tex_tags.append(f"PENTATONIC({pc_lut[tpc]}maj)")
                            break
                high_ns = [n for n in notes if n["midi"] >= 68 and n["dur"] <= 0.22]
                high_pcs = {n["pc"] for n in high_ns}
                if 6 <= len(pcs_set) <= 7 and len(high_ns) >= 16 and 3 <= len(high_pcs) <= 4:
                    for kpc in range(12):
                        if pcs_set.issubset({(kpc + iv) % 12 for iv in diat_maj}):
                            nb = max(1, int(m_dur))
                            bh = sum(1 for bo in range(nb) if {n["pc"] for n in high_ns if bo - 1e-4 <= n["on"] < bo + 1.0 - 1e-4} == high_pcs)
                            if bh >= max(3, nb):
                                low_h = min(high_ns, key=lambda x: x["midi"])["pc"]
                                tex_tags.append(f"OSTINATO_DIATONIC({pc_lut[low_h]}_4pc/{pc_lut[kpc]}maj)")
                                break
                low_beats = {}
                for bo in range(max(1, int(m_dur))):
                    bl = [n for n in notes if n["on"] < bo + 0.5 and n["on"] + n["dur"] > bo + 1e-4 and n["midi"] <= 52]
                    if bl:
                        low_beats[bo] = min(bl, key=lambda x: x["midi"])["pc"]
                if len(low_beats) >= max(2, int(m_dur) - 1) and len(set(low_beats.values())) == 1:
                    tex_tags.append(f"PEDAL({pc_lut[next(iter(low_beats.values()))]})")

            step = 1.0 if m_dur > 6.0 else 0.5
            slot_objs: list[dict[str, Any]] = []
            t = 0.0
            anchor_midi = 999
            anchor_t = -99.0
            while t < m_dur - 1e-4:
                t2 = min(m_dur, t + step)
                sl_att = [n for n in notes if t - 1e-4 <= n["on"] < t2 - 1e-4]
                sl_held = [n for n in notes if n["on"] < t - 1e-4 and n["on"] + n["dur"] > t + 1e-4 and n["midi"] <= 55]
                if sl_att or sl_held:
                    core_ns = []
                    decor_ns = []
                    for n in sl_att:
                        at_head = (n["on"] - t) <= 0.09
                        is_nct = (n["dur"] <= 0.17 and n["nct"] in ("PT", "NT") and not at_head and n["midi"] > 58) or (n["dur"] <= 0.13 and not at_head and n["nct"] in ("PT", "NT"))
                        (decor_ns if is_nct else core_ns).append(n)
                    if not core_ns:
                        core_ns = sl_att
                    low_n = min(sl_att + sl_held, key=lambda x: x["midi"])
                    low_att = min(sl_att, key=lambda x: x["midi"]) if sl_att else low_n
                    head_ns = [n for n in sl_att if (n["on"] - t) <= 0.06]
                    core_pcs_ord: list[str] = []
                    seen_pc: set[int] = set()
                    for n in sorted(sl_held, key=lambda x: x["midi"]) + sorted(head_ns, key=lambda x: x["midi"]) + sorted(core_ns, key=lambda x: (-x["dur"], x["midi"])):
                        if n["pc"] not in seen_pc:
                            seen_pc.add(n["pc"])
                            core_pcs_ord.append(n["pc_sp"])
                    decor_pcs = [n["pc_sp"] for n in sorted(decor_ns, key=lambda x: x["midi"]) if n["pc"] not in seen_pc]
                    decor_pcs = list(dict.fromkeys(decor_pcs))

                    b = round(t + 1.0, 2)
                    is_strong = abs(b - 1.0) < 0.05 or abs(b - 3.0) < 0.05
                    is_arp = False
                    if is_strong or low_att["midi"] <= anchor_midi + 5:
                        anchor_midi = low_n["midi"]
                        anchor_t = t
                    elif (t - anchor_t) <= 1.55 and low_att["midi"] >= anchor_midi + 9:
                        is_arp = True

                    # Mechanism 1: Note durations X(dur) for notes >= 0.45 qb in LH/RH
                    lh_ns = [n for n in sl_att if n["staff"] != "1"]
                    rh_ns = [n for n in sl_att if n["staff"] == "1"]
                    lh_sp = [s for _, s in sorted({(n["midi"], _fmt_dur_note(n)) for n in lh_ns})[:5]]
                    rh_sp = [s for _, s in sorted({(n["midi"], _fmt_dur_note(n)) for n in rh_ns})[:6]]
                    held_sp = [sp for _, sp in sorted({(n["midi"], n["sp"]) for n in sl_held})[:2]]

                    # Slot-level structural annotations (Mechanisms 4 & 5)
                    slot_hints: list[str] = []
                    # Mechanism 4: Cross-bar bass anticipation (2nd half low note holding to barline & matching next_m_bass or tied)
                    if t >= m_dur * 0.5 - 1e-4 and next_bass is not None:
                        antic = [
                            n for n in sl_att
                            if n["midi"] <= 55
                            and n["on"] + n["dur"] >= m_dur - 0.15
                            and (n["tie_start"] or n["pc"] == next_bass["pc"])
                            and (b1_bass is None or n["pc"] != b1_bass["pc"])
                        ]
                        if antic:
                            a_low = min(antic, key=lambda x: x["midi"])
                            slot_hints.append(f"<BASS_ANTICIPATION_TO_NEXT_BAR({a_low['sp']})>")
                    # Mechanism 5: Neutral hand-crossing observation (LH long M3 strictly above faster RH notes)
                    if lh_ns and rh_ns:
                        min_lh = min(n["midi"] for n in lh_ns)
                        min_rh_n = min(rh_ns, key=lambda x: x["midi"])
                        lh_long = [n for n in lh_ns if n["dur"] >= 0.45]
                        rh_fast = [n for n in rh_ns if n["dur"] <= 0.30]
                        if min_lh > min_rh_n["midi"] and len(lh_long) >= 2 and len(rh_fast) >= 2:
                            lh_sorted = sorted(lh_long, key=lambda x: x["midi"])
                            m3_pair = None
                            for i_a in range(len(lh_sorted)):
                                for i_b in range(i_a + 1, len(lh_sorted)):
                                    if (lh_sorted[i_b]["midi"] - lh_sorted[i_a]["midi"]) % 12 == 4:
                                        m3_pair = (lh_sorted[i_a]["pc_sp"], lh_sorted[i_b]["pc_sp"])
                                        break
                                if m3_pair:
                                    break
                            if m3_pair:
                                slot_hints.append(f"<HAND_CROSS(LH_long_M3={m3_pair[0]}-{m3_pair[1]} over RH_low={min_rh_n['sp']})>")

                    slot_objs.append({
                        "b": b, "low_sp": low_n["sp"], "core_pcs": core_pcs_ord, "core_pc_set": seen_pc,
                        "decor_pcs": decor_pcs, "is_arp": is_arp, "lh": lh_sp, "rh": rh_sp,
                        "held": held_sp, "hints": slot_hints,
                    })
                t = t2

            if len(slot_objs) >= 3:
                shifts = []
                for idx_s in range(1, len(slot_objs)):
                    s0, s1 = slot_objs[idx_s - 1]["core_pc_set"], slot_objs[idx_s]["core_pc_set"]
                    if len(s0) >= 3 and len(s1) >= 3:
                        for sh in (1, -1, 2, -2, 3, -3, 4, -4):
                            if {(p + sh) % 12 for p in s0} == s1:
                                shifts.append(sh)
                                break
                if len(shifts) >= 2 and len(set(shifts)) == 1:
                    tex_tags.append(f"PARALLEL_PLANING({shifts[0]:+d}st)")

            all_pcs = sorted({n["pc"] for n in notes})
            pc_names = [pc_lut[p] for p in all_pcs]
            ped_s = (" Ped:" + ",".join(f"b{b}:{tp}" for b, tp in pedals)) if pedals else ""
            nb_s = f", next_m_bass={next_bass['sp']}" if next_bass is not None else ""
            tex_s = (" [" + " ".join(tex_tags) + "]") if tex_tags else ""
            hdr = f"m.{mnum:02d} (ts={cur_ts}, dur={m_dur:g}, key={_MOD_FIFTHS_KEY.get(cur_fifths, 'C')}, n={len(notes)}, pcs={','.join(pc_names)}{nb_s}{ped_s}){tex_s}"
            detail_slots = []
            comp_slots = []
            for so in slot_objs:
                arp_t = "↳ARP↑ " if so["is_arp"] else ""
                dec_s = f" (nct:{','.join(so['decor_pcs'])})" if so["decor_pcs"] else ""
                held_s = f" held:{','.join(so['held'])}" if so["held"] else ""
                hint_s = (" " + " ".join(so["hints"])) if so["hints"] else ""
                detail_slots.append(
                    f"b{so['b']:.1f} {arp_t}CORE[{','.join(so['core_pcs'])}]{dec_s} | bass={so['low_sp']}{held_s} | LH={','.join(so['lh']) or '-'} | RH={','.join(so['rh']) or '-'}{hint_s}"
                )
                comp_slots.append(
                    f"b{so['b']:g}↳({','.join(so['core_pcs'][:4])})" if so["is_arp"]
                    else f"b{so['b']:g}:{so['low_sp']}[{','.join(so['core_pcs'][:6])}]"
                )
            bar_lines[mnum] = hdr + ("\n  " + "\n  ".join(detail_slots) if detail_slots else "\n  (rest)")
            compact_lines[mnum] = f"m.{mnum:02d}({cur_ts}{tex_s}): " + (" | ".join(comp_slots) if comp_slots else "(rest)")
    else:
        # Multi-part / orchestral full-score structural reduction (with true XML pitch spelling,
        # key-signature tracking, held (~) vs attack & duration tags, long-pedal detection, and suspension detection)
        w_notes = sorted(w_notes_all, key=lambda x: x.onset_qb)
        onsets = [n.onset_qb for n in w_notes]

        # Extract true concert-pitch spelling, per-measure key signatures, and orchestral part roles (plucked accomp vs sustained strings/winds)
        _step_pc_mp = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
        _alt_s_mp = {-2: "bb", -1: "b", 0: "", 1: "#", 2: "##"}
        _accomp_kw_mp = ("harp", "harfe", "piano", "klavier", "celesta", "guitar", "lute", "pizz")
        mp_spell_lookup: dict[tuple[float, int], str] = {}
        mp_sust_lookup: dict[tuple[float, int], bool] = {}
        mp_key_fifths: dict[int, int] = {}
        try:
            tree_mp = ET.parse(xml_p)
            root_mp = tree_mp.getroot()
            part_names_mp = {
                sp.attrib.get("id", ""): (sp.findtext("part-name") or "").lower()
                for sp in root_mp.findall(".//score-part")
            }
            for p_idx_mp, part_el in enumerate(root_mp.findall("part")):
                pid_mp = part_el.attrib.get("id", "")
                pname_mp = part_names_mp.get(pid_mp, "")
                is_accomp_part = any(kw in pname_mp for kw in _accomp_kw_mp)
                divs = 1
                cur_f = 0
                cur_t_semi = 0
                for m_el in part_el.findall("measure"):
                    mn_raw = m_el.attrib.get("number", "")
                    if not mn_raw.isdigit():
                        continue
                    mn_i = int(mn_raw)
                    if mn_i not in m_by_idx:
                        continue
                    m_on_q = float(m_by_idx[mn_i]["onset_qb"])
                    attr_el = m_el.find("attributes")
                    if attr_el is not None:
                        dv = attr_el.findtext("divisions")
                        if dv and dv.isdigit() and int(dv) > 0:
                            divs = int(dv)
                        kf = attr_el.find("key/fifths")
                        if kf is not None and kf.text:
                            try:
                                cur_f = int(kf.text.strip())
                                # Record explicit key-signature change from any non-transposing part (preferring majority/latest explicit change)
                                if cur_t_semi == 0:
                                    mp_key_fifths[mn_i] = cur_f
                            except ValueError:
                                pass
                        tr = attr_el.find("transpose/chromatic")
                        if tr is not None and tr.text:
                            try:
                                cur_t_semi = int(tr.text.strip())
                            except ValueError:
                                pass
                    if p_idx_mp == 0 and mn_i not in mp_key_fifths:
                        mp_key_fifths[mn_i] = cur_f
                    cur_div = 0
                    last_div = 0
                    for ch in m_el:
                        if ch.tag == "backup":
                            d = int(ch.findtext("duration") or 0)
                            cur_div = max(0, cur_div - d)
                        elif ch.tag == "forward":
                            cur_div += int(ch.findtext("duration") or 0)
                        elif ch.tag == "note":
                            if ch.find("grace") is not None:
                                continue
                            is_ch = ch.find("chord") is not None
                            d = int(ch.findtext("duration") or 0)
                            on_div = last_div if is_ch else cur_div
                            if not is_ch:
                                last_div = cur_div
                                cur_div += d
                            pit = ch.find("pitch")
                            if pit is None:
                                continue
                            st = pit.findtext("step") or "C"
                            al = int(round(float(pit.findtext("alter") or 0)))
                            oc = int(pit.findtext("octave") or 4)
                            midi_v = (oc + 1) * 12 + _step_pc_mp.get(st, 0) + al + cur_t_semi
                            key_n_mp = (round(m_on_q + on_div / divs, 3), midi_v)
                            if cur_t_semi == 0:
                                sp_pc = f"{st}{_alt_s_mp.get(al, '')}"
                                mp_spell_lookup[key_n_mp] = sp_pc
                            if not is_accomp_part:
                                mp_sust_lookup[key_n_mp] = True
                    # Propagate explicit key-signature changes smoothly across subsequent measures
        except Exception:
            pass
        if mp_key_fifths:
            last_kf = 0
            for mn_k in m_indices:
                if mn_k in mp_key_fifths:
                    last_kf = mp_key_fifths[mn_k]
                else:
                    mp_key_fifths[mn_k] = last_kf

        def _mp_pc_name(note_obj: Any, mnum_i: int) -> str:
            sp = mp_spell_lookup.get((round(note_obj.onset_qb, 3), note_obj.midi))
            if sp:
                return sp
            kf = mp_key_fifths.get(mnum_i, 0)
            return (_MOD_PC_FLAT if kf < 0 else _MOD_PC_SHARP)[note_obj.pc]

        def _mp_fmt_note(note_obj: Any, mnum_i: int, slot_t: float) -> str:
            pc_s = _mp_pc_name(note_obj, mnum_i)
            oct_n = note_obj.midi // 12 - 1
            dur_q = max(0.0, note_obj.offset_qb - note_obj.onset_qb)
            held_pref = "~" if note_obj.onset_qb < slot_t - 0.05 else ""
            dur_suf = f"({dur_q:.2g})" if dur_q >= 0.95 else ""
            return f"{held_pref}{pc_s}{oct_n}{dur_suf}"

        # Pass 1: per-measure strong-beat bass for lookahead & multi-bar pedal detection
        mp_first_bass: dict[int, str] = {}
        mp_first_bass_pc: dict[int, int] = {}
        for mnum in m_indices:
            mm = m_by_idx[mnum]
            b0 = float(mm["onset_qb"])
            b1 = b0 + float(mm["dur_qb"])
            hi = bisect.bisect_right(onsets, b1 + 1e-4)
            lo = bisect.bisect_left(onsets, b0 - 16.0)
            ms = [n for n in w_notes[lo:hi] if n.offset_qb > b0 + 1e-4 and n.onset_qb < b1 - 1e-4]
            b1_ms = [n for n in ms if n.onset_qb < b0 + 0.5] or ms
            if b1_ms:
                ln = min(b1_ms, key=lambda x: x.midi)
                mp_first_bass[mnum] = f"{_mp_pc_name(ln, mnum)}{ln.midi // 12 - 1}"
                mp_first_bass_pc[mnum] = ln.pc

        # Detect multi-bar bass pedal runs (consecutive >= 2 bars sharing lowest bass PC)
        mp_pedal_run: dict[int, tuple[str, int]] = {}
        run_start = 0
        while run_start < len(m_indices):
            m0 = m_indices[run_start]
            bpc0 = mp_first_bass_pc.get(m0)
            if bpc0 is None:
                run_start += 1
                continue
            run_end = run_start + 1
            while run_end < len(m_indices) and mp_first_bass_pc.get(m_indices[run_end]) == bpc0:
                run_end += 1
            run_len = run_end - run_start
            if run_len >= 2:
                for k_i in range(run_start, run_end):
                    mn_k = m_indices[k_i]
                    bname = re.sub(r"-?\d+$", "", mp_first_bass.get(mn_k, ""))
                    mp_pedal_run[mn_k] = (bname, run_len)
            run_start = run_end

        prev_slot_state: dict[str, Any] | None = None
        for idx_m, mnum in enumerate(m_indices):
            mm = m_by_idx[mnum]
            b0 = float(mm["onset_qb"])
            m_dur = float(mm["dur_qb"])
            b1 = b0 + m_dur
            hi = bisect.bisect_right(onsets, b1 + 1e-4)
            lo = bisect.bisect_left(onsets, b0 - 16.0)
            ms = [n for n in w_notes[lo:hi] if n.offset_qb > b0 + 1e-4 and n.onset_qb < b1 - 1e-4]
            step = 1.0 if m_dur > 6.0 else 0.5
            slot_strs = []
            comp_slots = []
            t = b0
            bar_bass_pcs: set[int] = set()
            while t < b1 - 1e-4:
                t2 = min(b1, t + step)
                sl = [n for n in ms if n.offset_qb > t + 1e-4 and n.onset_qb < t2 - 1e-4]
                if sl:
                    low_n = min(sl, key=lambda x: x.midi)
                    low_m = low_n.midi
                    hi_n = max(sl, key=lambda x: x.midi)
                    hi_m = hi_n.midi
                    bar_bass_pcs.add(low_n.pc)

                    # Deduplicate by midi, keeping longest note per midi in this slot
                    by_midi: dict[int, Any] = {}
                    for n in sl:
                        prev_n = by_midi.get(n.midi)
                        if prev_n is None or (n.offset_qb - n.onset_qb) > (prev_n.offset_qb - prev_n.onset_qb):
                            by_midi[n.midi] = n
                    uniq_sl = [by_midi[k] for k in sorted(by_midi.keys())]

                    bass_ns = [(n.midi, _mp_fmt_note(n, mnum, t)) for n in uniq_sl if n.midi <= low_m + 12]
                    high_ns = [(n.midi, _mp_fmt_note(n, mnum, t)) for n in uniq_sl if n.midi >= max(low_m + 13, hi_m - 12)]
                    mid_ns = [(n.midi, _mp_fmt_note(n, mnum, t)) for n in uniq_sl if low_m + 12 < n.midi < max(low_m + 13, hi_m - 12)]
                    core_pcs_ord = list(dict.fromkeys(_mp_pc_name(n, mnum) for n in sorted(uniq_sl, key=lambda x: (x.nct_tag in ("PT", "NT"), x.midi))))

                    # Suspension / single-voice step resolution detector (general tonal music theory):
                    # When lowest bass PC is unchanged and a newly attacked upper/inner note resolves down by 1-2 semitones
                    # from a held pitch in the previous slot (classic 4-3, 9-8, 6-5 suspension resolution)
                    sus_hints: list[str] = []
                    if prev_slot_state is not None and prev_slot_state["low_pc"] == low_n.pc:
                        prev_midis = prev_slot_state["midis"]
                        new_attacks = [n for n in uniq_sl if abs(n.onset_qb - t) < 0.12 and n.midi > low_m + 2]
                        for na in new_attacks:
                            for dm in (1, 2):
                                pm = na.midi + dm
                                if pm in prev_midis and pm not in by_midi:
                                    p_obj = prev_midis[pm]
                                    # Check if resolving note was held >= 0.5 qb before resolving
                                    if p_obj.offset_qb - p_obj.onset_qb >= 0.45:
                                        iv_res = (na.pc - low_n.pc) % 12
                                        p_sp = f"{_mp_pc_name(p_obj, mnum)}{pm // 12 - 1}"
                                        c_sp = f"{_mp_pc_name(na, mnum)}{na.midi // 12 - 1}"
                                        if iv_res in (3, 4, 0, 5, 7, 8, 9):
                                            sus_hints.append(f"<SUS_RESOLVE({p_sp}->{c_sp})>")
                                            break
                    sus_hints = list(dict.fromkeys(sus_hints))[:2]
                    # Passing-bass under held upper harmony detector:
                    # Lowest bass steps by 1-4 semitones while >=2 upper pitches remain continuously held (~)
                    if prev_slot_state is not None and prev_slot_state["low_pc"] != low_n.pc:
                        low_diff = abs(low_n.midi - prev_slot_state["low_midi"])
                        held_upper = [n for n in uniq_sl if n.midi > low_m + 5 and n.onset_qb < t - 0.05]
                        held_upper_pcs = {n.pc for n in held_upper}
                        if 1 <= low_diff <= 4 and len(held_upper_pcs) >= 2:
                            p_b = f"{_mp_pc_name(prev_slot_state['low_obj'], mnum)}{prev_slot_state['low_midi'] // 12 - 1}"
                            c_b = f"{_mp_pc_name(low_n, mnum)}{low_m // 12 - 1}"
                            sus_hints.append(f"<BASS_WALK_UNDER_HELD({p_b}->{c_b})>")

                    # Same-beat accidental conflict detector (catches OMR missed natural/accidental like Bb3 + B3 simultaneously)
                    slot_midis_sorted = sorted(by_midi.keys())
                    for ia in range(len(slot_midis_sorted) - 1):
                        m_a, m_b = slot_midis_sorted[ia], slot_midis_sorted[ia + 1]
                        if m_b - m_a == 1:
                            na_s, nb_s = _mp_pc_name(by_midi[m_a], mnum), _mp_pc_name(by_midi[m_b], mnum)
                            if na_s and nb_s and na_s[0] == nb_s[0]:
                                sus_hints.append(f"<ACC_CONFLICT({na_s}{m_a//12-1}/{nb_s}{m_b//12-1})>")
                                break

                    # Sustained ensemble (non-plucked/non-harp) pitch-class backbone for orchestral clarity
                    sust_pcs = list(dict.fromkeys(
                        _mp_pc_name(n, mnum) for n in sorted(uniq_sl, key=lambda x: (-(x.offset_qb - x.onset_qb), x.midi))
                        if mp_sust_lookup.get((round(n.onset_qb, 3), n.midi), False)
                    ))

                    parts_s = [f"CORE[{','.join(core_pcs_ord[:7])}]"]
                    if sust_pcs and sust_pcs != core_pcs_ord[:len(sust_pcs)]:
                        parts_s.append(f"ENS[{','.join(sust_pcs[:6])}]")
                    parts_s.append("BASS:" + ",".join(sp for _, sp in bass_ns[:6]))
                    if mid_ns:
                        parts_s.append("MID:" + ",".join(sp for _, sp in mid_ns[:8]))
                    if high_ns:
                        parts_s.append("HIGH:" + ",".join(sp for _, sp in high_ns[:8]))
                    if sus_hints:
                        parts_s.append(" ".join(sus_hints))
                    slot_strs.append(f"b{t - b0 + 1.0:.1f} {' | '.join(parts_s)}")
                    comp_slots.append(f"b{t - b0 + 1.0:g}:{_mp_pc_name(low_n, mnum)}{low_m // 12 - 1}[{','.join(core_pcs_ord[:6])}]")
                    prev_slot_state = {"low_pc": low_n.pc, "low_midi": low_m, "low_obj": low_n, "midis": by_midi}
                t = t2
            kf_m = mp_key_fifths.get(mnum, 0)
            all_pcs_sp = list(dict.fromkeys(_mp_pc_name(n, mnum) for n in sorted(ms, key=lambda x: x.pc)))
            next_mn = m_indices[idx_m + 1] if idx_m + 1 < len(m_indices) else None
            nb_s = f", next_m_bass={mp_first_bass[next_mn]}" if (next_mn and next_mn in mp_first_bass) else ""
            tex_mp: list[str] = []
            if mnum in mp_pedal_run:
                p_nm, p_ln = mp_pedal_run[mnum]
                tex_mp.append(f"LONG_PEDAL({p_nm},{p_ln}bars)")
            elif len(bar_bass_pcs) == 1 and len(slot_strs) >= 4:
                b_nm = re.sub(r"-?\d+$", "", mp_first_bass.get(mnum, ""))
                if b_nm:
                    tex_mp.append(f"BAR_PEDAL({b_nm})")
            tex_s = (" [" + " ".join(tex_mp) + "]") if tex_mp else ""
            hdr = f"m.{mnum:02d} (dur={m_dur:g}, key={_MOD_FIFTHS_KEY.get(kf_m, 'C')}, n={len(ms)}, pcs={','.join(all_pcs_sp)}{nb_s}){tex_s}"
            bar_lines[mnum] = hdr + ("\n  " + "\n  ".join(slot_strs) if slot_strs else "\n  (rest)")
            compact_lines[mnum] = f"m.{mnum:02d}({tex_mp[0] if tex_mp else _MOD_FIFTHS_KEY.get(kf_m, 'C')}): " + (" | ".join(comp_slots) if comp_slots else "(rest)")

    # Universal Pure-Score Self-Similarity Detector (parallel passages & transposed sequences)
    # Works for any single-part or multi-part score without any metadata or external knowledge.
    import math as _math
    _m_vecs: dict[int, list[float]] = {}
    for _mn in m_indices:
        _mm = m_by_idx[_mn]
        _b0, _b1 = float(_mm["onset_qb"]), float(_mm["onset_qb"]) + float(_mm["dur_qb"])
        _vec = [0.0] * 12
        for _n in w_notes_all:
            if _n.offset_qb > _b0 + 1e-4 and _n.onset_qb < _b1 - 1e-4:
                _vec[_n.pc] += min(_n.offset_qb, _b1) - max(_n.onset_qb, _b0)
        _nrm = _math.sqrt(sum(v * v for v in _vec))
        if _nrm > 1e-6:
            _m_vecs[_mn] = [v / _nrm for v in _vec]

    def _cos_sh(a: list[float], b: list[float], sh: int = 0) -> float:
        return sum(a[k] * b[(k + sh) % 12] for k in range(12))

    parallel_spans: list[dict[str, Any]] = []
    seq_spans: list[dict[str, Any]] = []
    parallel_bar_tag: dict[int, str] = {}
    if len(m_indices) >= 12:
        # 1. Longest diagonal exact-key parallel passages (length >= 4 bars, non-trivial avg cos >= 0.89)
        used_diag: set[tuple[int, int]] = set()
        for i_s in range(len(m_indices)):
            for j_s in range(i_s + 8, len(m_indices)):
                if (i_s, j_s) in used_diag:
                    continue
                L = 0
                sims: list[float] = []
                while i_s + L < j_s and j_s + L < len(m_indices):
                    m1, m2 = m_indices[i_s + L], m_indices[j_s + L]
                    v1, v2 = _m_vecs.get(m1), _m_vecs.get(m2)
                    if v1 is None or v2 is None:
                        break
                    sc = _cos_sh(v1, v2, 0)
                    if sc < 0.78:
                        break
                    sims.append(sc)
                    L += 1
                if L >= 4 and (sum(sims) / L) >= 0.89:
                    for k_u in range(L):
                        used_diag.add((i_s + k_u, j_s + k_u))
                    ms1, me1 = m_indices[i_s], m_indices[i_s + L - 1]
                    ms2, me2 = m_indices[j_s], m_indices[j_s + L - 1]
                    avg_sc = round(sum(sims) / L, 3)
                    # Filter out trivial static single-chord pedal repeats (require >= 4 distinct PCs across span)
                    span_pcs = {k for idx_k in range(i_s, i_s + L) for k, val in enumerate(_m_vecs.get(m_indices[idx_k], [])) if val > 0.15}
                    if len(span_pcs) >= 5:
                        parallel_spans.append({
                            "src": [ms1, me1], "dst": [ms2, me2], "len": L, "shift": 0, "sim": avg_sc,
                        })
                        for k_u in range(L):
                            m_src, m_dst = m_indices[i_s + k_u], m_indices[j_s + k_u]
                            parallel_bar_tag.setdefault(m_dst, f"PARALLEL:m.{m_src}")
                            parallel_bar_tag.setdefault(m_src, f"PARALLEL:m.{m_dst}")

        # 2. Nearby transposed sequences (length >= 2 bars, gap 2..5 bars, shift in -4..-1 or 1..4)
        for i_s in range(len(m_indices) - 1):
            for gap in range(2, 6):
                j_s = i_s + gap
                if j_s + 1 >= len(m_indices):
                    continue
                for sh in (-2, -1, -3, 2, 1, 3):
                    m1a, m1b = m_indices[i_s], m_indices[i_s + 1]
                    m2a, m2b = m_indices[j_s], m_indices[j_s + 1]
                    v1a, v1b = _m_vecs.get(m1a), _m_vecs.get(m1b)
                    v2a, v2b = _m_vecs.get(m2a), _m_vecs.get(m2b)
                    if not (v1a and v1b and v2a and v2b):
                        continue
                    s_a, s_b = _cos_sh(v1a, v2a, sh), _cos_sh(v1b, v2b, sh)
                    if s_a >= 0.84 and s_b >= 0.84:
                        avg_sc = round((s_a + s_b) / 2.0, 3)
                        if not any(abs(x["src"][0] - m1a) <= 1 and abs(x["dst"][0] - m2a) <= 1 and x["shift"] == sh for x in seq_spans):
                            seq_spans.append({"src": [m1a, m1b], "dst": [m2a, m2b], "len": 2, "shift": sh, "sim": avg_sc})
                            parallel_bar_tag.setdefault(m2a, f"SEQ:m.{m1a}({sh:+d}st)")
                            parallel_bar_tag.setdefault(m2b, f"SEQ:m.{m1b}({sh:+d}st)")

    # Enrich slices with deterministic acoustic audio-chroma salience, counterpoint/pedal/OMR tags, and voice-leading
    salience_bundle: dict[str, Any] | None = None
    try:
        salience_bundle = analyze_score_salience_bundle(xml_p, modern_mode=(parts_count <= 1))
        (out_dir / "acoustic_salience.json").write_text(
            json.dumps(
                {
                    "total_measures": salience_bundle["total_measures"],
                    "parts_count": salience_bundle["parts_count"],
                    "bar_tags": {str(k): v for k, v in salience_bundle["bar_tags"].items()},
                    "parallel_spans": salience_bundle["parallel_spans"],
                    "sequence_spans": salience_bundle["sequence_spans"],
                    "beats": {str(k): v for k, v in salience_bundle["beats"].items()},
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        for mn_s in m_indices:
            if mn_s not in bar_lines:
                continue
            tags_s = [t for t in salience_bundle["bar_tags"].get(mn_s, []) if not t.startswith("[LONG_PEDAL")]
            beats_s = salience_bundle["beats"].get(mn_s, [])
            if parts_count > 1:
                if tags_s:
                    first_nl = bar_lines[mn_s].find("\n")
                    t_str = " " + " ".join(tags_s)
                    if first_nl > 0:
                        bar_lines[mn_s] = bar_lines[mn_s][:first_nl] + t_str + bar_lines[mn_s][first_nl:]
                    else:
                        bar_lines[mn_s] += t_str
                top_lines = []
                for bi in beats_s:
                    is_main = abs(float(bi["beat"]) - round(float(bi["beat"]))) < 0.05
                    if not is_main and float(bi.get("nov", 0.0)) < 0.20:
                        continue
                    nf = "*CHG*" if float(bi.get("nov", 0.0)) >= 0.30 else ("~chg" if float(bi.get("nov", 0.0)) >= 0.14 else "")
                    top_lines.append(
                        f"  [AUDIO b{bi['beat']:g} nov={bi['nov']:.2f}{nf}] E=[{','.join(bi['top_pcs'][:5])}] => TOP3: {' | '.join(bi['cands'])}"
                    )
                vl_lines = salience_bundle["bar_vl"].get(mn_s, [])
                extra_sec = []
                if top_lines:
                    extra_sec.extend(top_lines)
                if vl_lines:
                    extra_sec.append("  [VOICE-LEADING]")
                    extra_sec.extend(vl_lines)
                if extra_sec:
                    bar_lines[mn_s] += "\n" + "\n".join(extra_sec)
            else:
                # Single-part keyboard/piano: append compact beat-1/beat-3 acoustic-chroma & novelty summary without disturbing LH/RH layout
                main_bs = [bi for bi in beats_s if abs(float(bi["beat"]) - round(float(bi["beat"]))) < 0.05 and bi.get("cands")]
                if main_bs:
                    ac_toks = [f"b{bi['beat']:g}(nov={bi['nov']:.2f}):{bi['cands'][0]}" for bi in main_bs[:4]]
                    bar_lines[mn_s] += "\n  ACOUSTIC_TOP: " + " | ".join(ac_toks)
    except Exception:
        salience_bundle = None

    # Inject [PARALLEL:m.X] / [SEQ:m.X] tags into bar_lines headers
    for mn_p, ptag in parallel_bar_tag.items():
        if mn_p in bar_lines:
            first_nl = bar_lines[mn_p].find("\n")
            if first_nl > 0:
                bar_lines[mn_p] = bar_lines[mn_p][:first_nl] + f" [{ptag}]" + bar_lines[mn_p][first_nl:]
            else:
                bar_lines[mn_p] += f" [{ptag}]"

    # Save structured parallel_map.json for Stage-2 Global Self-Consistency Critic
    (out_dir / "parallel_map.json").write_text(
        json.dumps({"parallel_spans": parallel_spans, "sequence_spans": seq_spans}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Write full-score single-window macro overview (for Stage-1 scale/pedal/rhythm planning)
    macro_path = out_dir / "macro_overview.txt"
    macro_hdr = [
        f"=== NoteLens 全曲宏观缩谱总览（共 {len(m_indices)} 小节，{parts_count} 轨） ===",
        "用途：先通览全曲识别多小节纯音阶色彩段（[PENTATONIC]/[OSTINATO_DIATONIC]，排除深低音和弦落地小节）、低音持续音段（[PEDAL]/[LONG_PEDAL]）与平行再现乐句，再分段精算。",
        "",
    ]
    if parallel_spans or seq_spans:
        macro_hdr.append("--- 自动探测平行再现乐句与移调模进（纯谱面自相似） ---")
        for sp in parallel_spans[:10]:
            macro_hdr.append(f"  [平行乐句] m.{sp['src'][0]}–m.{sp['src'][1]} <==> m.{sp['dst'][0]}–m.{sp['dst'][1]} (len={sp['len']}, sim={sp['sim']})")
        for sq in seq_spans[:8]:
            macro_hdr.append(f"  [移调模进] m.{sq['src'][0]}–m.{sq['src'][1]} --({sq['shift']:+d}st)--> m.{sq['dst'][0]}–m.{sq['dst'][1]} (sim={sq['sim']})")
        macro_hdr.append("")
    macro_path.write_text("\n".join(macro_hdr + [compact_lines.get(mn, f"m.{mn:02d}: (rest)") for mn in m_indices]) + "\n", encoding="utf-8")

    total_m = len(m_indices)
    eff_chunk = total_m if total_m <= 16 else max(10, int(chunk_bars))
    slices: list[dict[str, Any]] = []
    pos = 0
    s_idx = 0
    while pos < total_m:
        s_idx += 1
        end_pos = min(total_m, pos + eff_chunk)
        if 0 < total_m - end_pos < 6:
            end_pos = total_m
        t_start = m_indices[pos]
        t_end = m_indices[end_pos - 1]
        c_start = m_indices[max(0, pos - ctx_bars)]
        c_end = m_indices[min(total_m - 1, end_pos - 1 + ctx_bars)]

        lines = [
            f"=== NoteLens 现代和声结构缩谱切片 S{s_idx:02d}（共 {parts_count} 轨） ===",
            f"TARGET MEASURES TO LABEL: m.{t_start} through m.{t_end} (inclusive).",
            f"CONTEXT WINDOW PROVIDED: m.{c_start} through m.{c_end} (上下文小节仅用于判断连续性，不要输出到 JSON).",
            "Legend: CORE[...] = 去经过音主干音级(保留原谱真实升降号); (nct:...) = 短促经过音; ~X = 前拍延留音; X(dur) = 长音时值; ↳ARP↑ = 上行琶音延续; next_m_bass = 下小节第1拍低音; [PENTATONIC/OSTINATO_DIATONIC/PEDAL/LONG_PEDAL/BAR_PEDAL/OPEN_5TH_DRONE/PARALLEL_PLANING] = 织体提示; <SUS_RESOLVE>/<BASS_ANTICIPATION_TO_NEXT_BAR>/<HAND_CROSS> = 结构标注.",
            "",
        ]
        for mn in m_indices:
            if c_start <= mn <= c_end:
                tag = "[TARGET] " if t_start <= mn <= t_end else "[CONTEXT] "
                lines.append(tag + bar_lines.get(mn, f"m.{mn:02d} (rest)"))
        s_path = out_dir / f"slice_{s_idx:02d}_m{t_start:03d}_{t_end:03d}.txt"
        s_out = out_dir / f"slice_{s_idx:02d}_out.json"
        s_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        slices.append({
            "index": s_idx,
            "start_measure": t_start,
            "end_measure": t_end,
            "input_path": str(s_path),
            "output_path": str(s_out),
            "macro_overview_path": str(macro_path),
        })
        pos = end_pos

    return rules_path, slices


def _parse_local_key_str(kstr: str) -> tuple[str, int, str]:
    from app.step6_harmony.schema import PC_MAP
    s = (kstr or "C major").strip().replace("♭", "b").replace("♯", "#")
    m = re.match(r"^([A-Ga-g][#b]?)\s*(major|minor|maj|min|m)?", s, re.I)
    if not m:
        return "C major", 0, "major"
    root = m.group(1)[0].upper() + m.group(1)[1:]
    mod_raw = (m.group(2) or "major").lower()
    mode = "minor" if mod_raw.startswith("min") or mod_raw == "m" else "major"
    return f"{root} {mode}", PC_MAP.get(root, 0), mode


def apply_modern_events_files_to_analysis(
    analysis_id: str,
    input_paths: list[Path],
    *,
    preserve_style: bool = True,
    source_tag: str = "agent_full_v10",
) -> dict[str, Any]:
    """Ingest full-score Agent harmony JSON file(s) or slices dir (supports both classical & modern formats)."""
    data = load_analysis(analysis_id)
    if not data:
        raise FileNotFoundError(f"和声分析记录不存在: {analysis_id}")
    meta = data.get("score_meta") or {}
    measures = meta.get("measures") or []
    m_by_idx = {int(m["index"]): m for m in measures}
    total_qb = float(meta.get("total_qb") or 0.0)
    total_m = len(measures)
    key_segs = data.get("key_segments") or [
        {"start_measure": 1, "end_measure": total_m, "start_qb": 0.0, "end_qb": total_qb,
         "local_key": meta.get("initial_key_name") or "C major",
         "key_pc": int(meta.get("initial_key_pc") or 0),
         "key_mode": str(meta.get("initial_mode") or "major")}
    ]

    # Expand directories to sorted *.json files
    json_files: list[Path] = []
    for p in input_paths:
        if p.is_dir():
            cands = sorted(p.glob("slice_*_out.json")) or sorted(p.glob("*.json"))
            json_files.extend(cands)
        elif p.is_file():
            json_files.append(p)
        else:
            raise FileNotFoundError(f"找不到输入文件或目录: {p}")
    if not json_files:
        raise ValueError("未找到任何 JSON 事件文件")

    raw_items: list[dict[str, Any]] = []
    has_explicit_keys = False
    for jf in json_files:
        parsed = json.loads(jf.read_text(encoding="utf-8"))
        evs_in = parsed.get("events", []) if isinstance(parsed, dict) else (parsed if isinstance(parsed, list) else [])
        for ev in evs_in:
            if not isinstance(ev, dict):
                continue
            mi_raw = ev.get("measure", ev.get("measure_index"))
            sym_raw = ev.get("chord_symbol") or ev.get("symbol")
            if mi_raw is None or not sym_raw:
                continue
            mi = int(mi_raw)
            if mi not in m_by_idx:
                continue
            b = max(1.0, float(ev.get("beat", ev.get("beat_in_measure", 1.0))))
            mm = m_by_idx[mi]
            q = round(float(mm["onset_qb"]) + (b - 1.0), 4)
            sym = str(sym_raw).strip()
            is_scale = bool(ev.get("is_scale", False)) or sym.startswith("[")
            lk_raw = str(ev.get("local_key") or "").strip()
            if lk_raw:
                has_explicit_keys = True
            raw_items.append({
                "measure_index": mi,
                "beat_in_measure": b,
                "onset_qb": q,
                "chord_symbol": sym,
                "is_scale": is_scale,
                "local_key": lk_raw,
                "roman": str(ev.get("roman") or "").strip(),
                "commentary": str(ev.get("commentary") or "").strip(),
            })

    if not raw_items:
        raise ValueError("JSON 中未解析到有效的和声事件")

    raw_items.sort(key=lambda x: (x["onset_qb"], x["measure_index"]))
    deduped: list[dict[str, Any]] = []
    for item in raw_items:
        if deduped and abs(item["onset_qb"] - deduped[-1]["onset_qb"]) < 1e-3:
            deduped[-1] = item
            continue
        if (
            deduped
            and not item["is_scale"]
            and not deduped[-1]["is_scale"]
            and deduped[-1]["chord_symbol"] == item["chord_symbol"]
            and deduped[-1]["local_key"] == item["local_key"]
        ):
            continue
        deduped.append(item)

    def _lookup_key(q: float) -> tuple[str, int, str]:
        for s in key_segs:
            if float(s.get("start_qb", 0.0)) - 1e-4 <= q < float(s.get("end_qb", total_qb)) + 1e-4:
                return str(s.get("local_key") or "C major"), int(s.get("key_pc", 0)), str(s.get("key_mode") or "major")
        s0 = key_segs[-1]
        return str(s0.get("local_key") or "C major"), int(s0.get("key_pc", 0)), str(s0.get("key_mode") or "major")

    final_raw: list[dict[str, Any]] = []
    scale_cnt = 0
    for i, item in enumerate(deduped):
        t0 = float(item["onset_qb"])
        t1 = float(deduped[i + 1]["onset_qb"]) if i + 1 < len(deduped) else total_qb
        if t1 <= t0 + 1e-4:
            continue
        if item["local_key"]:
            lk, kpc, km = _parse_local_key_str(item["local_key"])
        else:
            lk, kpc, km = _lookup_key(0.5 * (t0 + t1))
        sym = item["chord_symbol"]
        if item["is_scale"]:
            scale_cnt += 1
            final_raw.append({
                "onset_qb": t0, "offset_qb": t1,
                "root_pc": kpc, "bass_pc": kpc, "quality": "scale",
                "local_key": lk, "key_pc": kpc, "key_mode": km,
                "chord_symbol": sym, "roman": sym, "degree": "音阶",
                "tsd": {"group": "color", "label": "音阶"},
                "func_override": "color",
                "source": source_tag,
            })
        else:
            sym = normalize_chord_symbol(sym)
            p = _parse_modern_symbol_basic(sym)
            r_pc = p["root_pc"] if p else kpc
            b_pc = p["bass_pc"] if p else r_pc
            fam = normalize_quality(p["fam"] if p else "", sym)
            dmap = _MOD_DEG_MIN if km == "minor" else _MOD_DEG_MAJ
            deg = dmap.get((r_pc - kpc) % 12, "I")
            if fam in ("m", "m7", "mMaj7", "m7b5", "dim", "dim7"):
                deg = deg.lower()
            rom_val = item["roman"] or deg
            from app.step6_harmony.theory_postprocess import classify_tsd_function
            tsd_val = (
                classify_tsd_function(rom_val, km)
                if str(data.get("style") or "classical").strip().lower() in ("classical", "romantic")
                else {"group": "T", "label": ""}
            )
            ev_obj = normalize_harmony_event({
                "onset_qb": t0, "offset_qb": t1,
                "root_pc": r_pc, "bass_pc": b_pc, "quality": fam,
                "local_key": lk, "key_pc": kpc, "key_mode": km,
                "chord_symbol": sym, "roman": rom_val, "degree": rom_val,
                "tsd": tsd_val,
                "source": source_tag,
                "audited": True,
            })
            if item.get("commentary"):
                ev_obj["commentary"] = item["commentary"]
            final_raw.append(ev_obj)

    annotated = _annotate_measure_positions(final_raw, measures)

    new_ksegs = key_segs
    if has_explicit_keys and annotated:
        rebuilt: list[dict[str, Any]] = []
        for ev in annotated:
            lk = str(ev.get("local_key") or "C major")
            if not rebuilt or rebuilt[-1]["local_key"] != lk:
                if rebuilt:
                    rebuilt[-1]["end_qb"] = float(ev["onset_qb"])
                    rebuilt[-1]["end_measure"] = max(
                        rebuilt[-1]["start_measure"],
                        int(ev["measure_index"]) - (1 if float(ev.get("beat_in_measure", 1.0)) <= 1.05 else 0),
                    )
                rebuilt.append({
                    "start_qb": float(ev["onset_qb"]),
                    "end_qb": total_qb,
                    "start_measure": int(ev["measure_index"]),
                    "end_measure": total_m,
                    "local_key": lk,
                    "key_pc": int(ev.get("key_pc", 0)),
                    "key_mode": str(ev.get("key_mode") or "major"),
                })
        if rebuilt:
            rebuilt[0]["start_qb"] = 0.0
            rebuilt[0]["start_measure"] = 1
            rebuilt[-1]["end_qb"] = total_qb
            rebuilt[-1]["end_measure"] = total_m
            new_ksegs = rebuilt

    updated = dict(data)
    if not preserve_style:
        updated["style"] = "modern"
    updated["engine"] = "external_agent"
    updated["engine_used"] = "external_agent"
    updated["agent_audited"] = True
    updated["key_segments"] = new_ksegs
    updated["raw_events"] = annotated
    updated["pp_events"] = annotated
    updated["pre_viterbi_events"] = annotated
    updated["events"] = annotated
    updated["suspicious_spans"] = []
    updated["stats"] = {
        **(data.get("stats") or {}),
        "events_count": len(annotated),
        "num_events": len(annotated),
        "num_key_segments": len(new_ksegs),
        "scale_color_bars": scale_cnt,
        "agent_full_files": len(json_files),
    }
    updated["_live_synced_files"] = _snapshot_agent_file_mtimes(get_step6_store_dir() / analysis_id)
    save_analysis(updated)
    comm_p, _ = write_commentary_context_file(updated)
    return {
        "analysis_id": analysis_id,
        "style": updated.get("style"),
        "files_ingested": len(json_files),
        "total_events": len(annotated),
        "key_segments": len(new_ksegs),
        "scale_color_events": scale_cnt,
        "commentary_dossier_path": str(comm_p),
    }


def _snapshot_agent_file_mtimes(store_dir: Path) -> dict[str, float]:
    """Snapshot current mtimes of all Agent output files under an analysis folder."""
    out: dict[str, float] = {}
    sdir = store_dir / "modern_slices"
    if sdir.is_dir():
        for pat in ("slice_*_out.json", "critic_h1_out.json", "critic_h2_out.json", "consensus_out.json"):
            for fp in sorted(sdir.glob(pat)):
                try:
                    out[f"modern_slices/{fp.name}"] = float(fp.stat().st_mtime)
                except OSError:
                    pass
    form_fp = store_dir / "agent_form.json"
    if form_fp.is_file():
        try:
            out["agent_form.json"] = float(form_fp.stat().st_mtime)
        except OSError:
            pass
    comm_fp = store_dir / "agent_commentary.json"
    if comm_fp.is_file():
        try:
            out["agent_commentary.json"] = float(comm_fp.stat().st_mtime)
        except OSError:
            pass
    return out


def _parse_slice_measure_bounds(slices_dir: Path, slice_out_path: Path) -> tuple[int | None, int | None]:
    """Infer target measure bounds for slice_XX_out.json from its companion slice_XX_mAAA_BBB.txt."""
    m_idx = re.match(r"^slice_(\d+)_out\.json$", slice_out_path.name)
    if not m_idx:
        return None, None
    idx_str = m_idx.group(1)
    for txt in sorted(slices_dir.glob(f"slice_{idx_str}_m*.txt")):
        m_rng = re.search(r"_m(\d+)_(\d+)\.txt$", txt.name)
        if m_rng:
            return int(m_rng.group(1)), int(m_rng.group(2))
    return None, None


def merge_range_events_into_analysis(
    data: dict[str, Any],
    raw_events_in: list[dict[str, Any]],
    *,
    start_measure: int | None = None,
    end_measure: int | None = None,
    source_tag: str = "agent_live_slice",
) -> tuple[dict[str, Any], int]:
    """Incrementally replace ONLY [start_measure, end_measure] events in analysis while keeping all other bars intact.

    Works for both Classical/Romantic (preserving local_key, roman, T/S/D, commentary) and Modern/Impressionist.
    """
    meta = data.get("score_meta") or {}
    measures = meta.get("measures") or []
    m_by_idx = {int(m["index"]): m for m in measures}
    total_qb = float(meta.get("total_qb") or 0.0)
    total_m = len(measures)
    is_classical = str(data.get("style") or "classical").strip().lower() in ("classical", "romantic")
    key_segs = list(data.get("key_segments") or [
        {
            "start_measure": 1, "end_measure": total_m,
            "start_qb": 0.0, "end_qb": total_qb,
            "local_key": meta.get("initial_key_name") or "C major",
            "key_pc": int(meta.get("initial_key_pc") or 0),
            "key_mode": str(meta.get("initial_mode") or "major"),
        }
    ])

    new_items: list[dict[str, Any]] = []
    has_explicit_keys = False
    for ev in raw_events_in:
        if not isinstance(ev, dict):
            continue
        sym_raw = ev.get("chord_symbol") or ev.get("symbol")
        mi_raw = ev.get("measure", ev.get("measure_index"))
        if mi_raw is None or not sym_raw:
            continue
        try:
            mi = int(mi_raw)
        except (TypeError, ValueError):
            continue
        if mi not in m_by_idx:
            continue
        b = max(1.0, float(ev.get("beat", ev.get("beat_in_measure", 1.0))))
        mm = m_by_idx[mi]
        q = round(float(mm["onset_qb"]) + (b - 1.0), 4)
        sym = str(sym_raw).strip()
        is_scale = bool(ev.get("is_scale", False)) or sym.startswith("[")
        lk_raw = str(ev.get("local_key") or "").strip()
        if lk_raw:
            has_explicit_keys = True
        new_items.append({
            "measure_index": mi,
            "beat_in_measure": b,
            "onset_qb": q,
            "chord_symbol": sym,
            "is_scale": is_scale,
            "local_key": lk_raw,
            "roman": str(ev.get("roman") or "").strip(),
            "commentary": str(ev.get("commentary") or "").strip(),
            "source": source_tag,
            "audited": True,
        })
    if not new_items:
        return data, 0

    m_lo = int(start_measure) if start_measure is not None else min(it["measure_index"] for it in new_items)
    m_hi = int(end_measure) if end_measure is not None else max(it["measure_index"] for it in new_items)
    if m_lo not in m_by_idx:
        m_lo = min(it["measure_index"] for it in new_items)
    if m_hi not in m_by_idx:
        m_hi = max(it["measure_index"] for it in new_items)
    q_lo = float(m_by_idx[m_lo]["onset_qb"])
    q_hi = float(m_by_idx[m_hi]["onset_qb"]) + float(m_by_idx[m_hi]["dur_qb"])

    kept_existing: list[dict[str, Any]] = []
    for ev in (data.get("events") or []):
        oq = float(ev.get("onset_qb") or 0.0)
        if oq < q_lo - 1e-3 or oq >= q_hi - 1e-3:
            sym = str(ev.get("chord_symbol") or "").strip()
            if not sym:
                continue
            lk = str(ev.get("local_key") or "").strip()
            if lk:
                has_explicit_keys = True
            kept_existing.append({
                "measure_index": int(ev.get("measure_index") or 1),
                "beat_in_measure": float(ev.get("beat_in_measure") or 1.0),
                "onset_qb": oq,
                "chord_symbol": sym,
                "is_scale": bool(ev.get("quality") == "scale") or sym.startswith("["),
                "local_key": lk,
                "roman": str(ev.get("roman") or "").strip(),
                "commentary": str(ev.get("commentary") or "").strip(),
                "source": str(ev.get("source") or "existing"),
                "audited": bool(ev.get("audited", False)),
            })

    combined = kept_existing + new_items
    combined.sort(key=lambda x: (x["onset_qb"], x["measure_index"]))
    deduped: list[dict[str, Any]] = []
    for item in combined:
        if deduped and abs(item["onset_qb"] - deduped[-1]["onset_qb"]) < 1e-3:
            deduped[-1] = item
            continue
        if (
            deduped
            and not item["is_scale"]
            and not deduped[-1]["is_scale"]
            and deduped[-1]["chord_symbol"] == item["chord_symbol"]
            and deduped[-1]["local_key"] == item["local_key"]
        ):
            continue
        deduped.append(item)

    def _lookup_key(q_pos: float) -> tuple[str, int, str]:
        for ks in key_segs:
            if float(ks.get("start_qb", 0.0)) - 1e-3 <= q_pos < float(ks.get("end_qb", total_qb + 1.0)) + 1e-3:
                return str(ks.get("local_key") or "C major"), int(ks.get("key_pc") or 0), str(ks.get("key_mode") or "major")
        ks = key_segs[-1]
        return str(ks.get("local_key") or "C major"), int(ks.get("key_pc") or 0), str(ks.get("key_mode") or "major")

    from app.step6_harmony.theory_postprocess import classify_tsd_function

    final_raw: list[dict[str, Any]] = []
    scale_cnt = 0
    for idx, item in enumerate(deduped):
        t0 = float(item["onset_qb"])
        t1 = float(deduped[idx + 1]["onset_qb"]) if idx + 1 < len(deduped) else total_qb
        if t1 <= t0 + 1e-4:
            continue
        if item["local_key"]:
            lk, kpc, km = _parse_local_key_str(item["local_key"])
        else:
            lk, kpc, km = _lookup_key(0.5 * (t0 + t1))
        sym = item["chord_symbol"]
        if item["is_scale"]:
            scale_cnt += 1
            final_raw.append({
                "onset_qb": t0, "offset_qb": t1,
                "root_pc": kpc, "bass_pc": kpc, "quality": "scale",
                "local_key": lk, "key_pc": kpc, "key_mode": km,
                "chord_symbol": sym, "roman": sym, "degree": "音阶",
                "tsd": {"group": "color", "label": "音阶"},
                "func_override": "color",
                "source": item["source"],
                "audited": item["audited"],
            })
        else:
            sym = normalize_chord_symbol(sym)
            p = _parse_modern_symbol_basic(sym)
            r_pc = p["root_pc"] if p else kpc
            b_pc = p["bass_pc"] if p else r_pc
            fam = normalize_quality(p["fam"] if p else "", sym)
            dmap = _MOD_DEG_MIN if km == "minor" else _MOD_DEG_MAJ
            deg = dmap.get((r_pc - kpc) % 12, "I")
            if fam in ("m", "m7", "mMaj7", "m7b5", "dim", "dim7"):
                deg = deg.lower()
            rom_val = item["roman"] or deg
            tsd_val = classify_tsd_function(rom_val, km) if is_classical else {"group": "T", "label": ""}
            ev_obj = normalize_harmony_event({
                "onset_qb": t0, "offset_qb": t1,
                "root_pc": r_pc, "bass_pc": b_pc, "quality": fam,
                "local_key": lk, "key_pc": kpc, "key_mode": km,
                "chord_symbol": sym, "roman": rom_val, "degree": rom_val,
                "tsd": tsd_val,
                "source": item["source"],
                "audited": item["audited"],
            })
            if item.get("commentary"):
                ev_obj["commentary"] = item["commentary"]
            final_raw.append(ev_obj)

    annotated = _annotate_measure_positions(final_raw, measures)
    new_ksegs = key_segs
    if has_explicit_keys and annotated:
        rebuilt: list[dict[str, Any]] = []
        for ev in annotated:
            lk = str(ev.get("local_key") or "C major")
            if not rebuilt or rebuilt[-1]["local_key"] != lk:
                if rebuilt:
                    rebuilt[-1]["end_qb"] = float(ev["onset_qb"])
                    rebuilt[-1]["end_measure"] = max(
                        rebuilt[-1]["start_measure"],
                        int(ev["measure_index"]) - (1 if float(ev.get("beat_in_measure", 1.0)) <= 1.05 else 0),
                    )
                rebuilt.append({
                    "start_qb": float(ev["onset_qb"]),
                    "end_qb": total_qb,
                    "start_measure": int(ev["measure_index"]),
                    "end_measure": total_m,
                    "local_key": lk,
                    "key_pc": int(ev.get("key_pc", 0)),
                    "key_mode": str(ev.get("key_mode") or "major"),
                })
        if rebuilt:
            rebuilt[0]["start_qb"] = 0.0
            rebuilt[0]["start_measure"] = 1
            rebuilt[-1]["end_qb"] = total_qb
            rebuilt[-1]["end_measure"] = total_m
            new_ksegs = rebuilt

    updated = dict(data)
    updated["key_segments"] = new_ksegs
    updated["raw_events"] = annotated
    updated["pp_events"] = annotated
    updated["pre_viterbi_events"] = annotated
    updated["events"] = annotated
    updated["agent_audited"] = True
    updated["stats"] = {
        **(data.get("stats") or {}),
        "events_count": len(annotated),
        "num_events": len(annotated),
        "num_key_segments": len(new_ksegs),
        "scale_color_bars": scale_cnt,
    }
    return updated, len(new_items)


def _describe_live_progress(store_dir: Path, data: dict[str, Any]) -> str:
    sdir = store_dir / "modern_slices"
    ev_n = len(data.get("events") or [])
    has_form = bool((data.get("form_analysis") or {}).get("macro_sections"))
    form_tag = " + 曲式" if has_form else ""
    has_comm = bool((data.get("commentary") or {}).get("passages") or (data.get("commentary") or {}).get("notes"))
    if not sdir.is_dir():
        return f"已同步 {ev_n} 个和弦{form_tag}" + ("（含解说）" if has_comm else "")
    total_slices = len(list(sdir.glob("slice_*_m*.txt")))
    done_slices = len(list(sdir.glob("slice_*_out.json")))
    has_cons = (sdir / "consensus_out.json").is_file()
    has_h1 = (sdir / "critic_h1_out.json").is_file()
    has_h2 = (sdir / "critic_h2_out.json").is_file()
    if has_comm and (has_cons or (has_h1 and has_h2)):
        return f"外部 Agent 全部完成（{ev_n} 个和弦{form_tag} + 三层解说）"
    if has_cons:
        return f"三视角共识完成（{ev_n} 个和弦{form_tag}）"
    if has_h1 and has_h2:
        return f"阶段二全曲终审完成（{ev_n} 个和弦{form_tag}）"
    if has_h1:
        return f"阶段二实时同步 · 上半部终审完成（当前 {ev_n} 个和弦{form_tag}）"
    if total_slices > 0 and done_slices > 0:
        return f"阶段一实时同步 · 切片 {done_slices}/{total_slices}（当前 {ev_n} 个和弦{form_tag}）"
    if has_form:
        return f"曲式结构已实时同步（当前 {ev_n} 个和弦）"
    return f"已同步 {ev_n} 个和弦"


def sync_live_agent_outputs(analysis_id: str) -> dict[str, Any]:
    """Incrementally ingest any newly written Agent slice/critic/commentary JSON files into harmony.json.

    Safe to call from a lightweight 2s frontend watcher: skips half-written JSON files cleanly,
    never downgrades finalized critic outputs with older slice drafts, and only writes harmony.json
    when genuinely newer files are detected.
    """
    safe_id = Path(str(analysis_id or "")).name
    store_dir = get_step6_store_dir() / safe_id
    h_fp = store_dir / "harmony.json"
    if not h_fp.is_file():
        raise FileNotFoundError(f"和声分析记录不存在: {analysis_id}")

    h_mtime = float(h_fp.stat().st_mtime)
    cur_files = _snapshot_agent_file_mtimes(store_dir)
    data = load_analysis(safe_id)
    if not data:
        raise FileNotFoundError(f"和声分析记录不存在: {analysis_id}")

    prev_synced = dict(data.get("_live_synced_files") or {})
    # For pre-existing records without _live_synced_files, only treat files strictly newer than harmony.json as unsynced
    unsynced: dict[str, float] = {}
    for rel, mt in cur_files.items():
        ref_mt = float(prev_synced.get(rel, h_mtime))
        if mt > ref_mt + 1e-4:
            unsynced[rel] = mt

    if not unsynced:
        return {
            "merged": False,
            "mtime": h_mtime,
            "live_status": _describe_live_progress(store_dir, data),
            "analysis": data,
        }

    sdir = store_dir / "modern_slices"
    meta = data.get("score_meta") or {}
    total_m = int(meta.get("measures_count") or len(meta.get("measures") or []) or 0)
    mid_m = max(1, (total_m + 1) // 2)
    merged_any = False
    new_synced = dict(prev_synced)
    # Seed baseline for already-older files so they never re-trigger later
    for rel, mt in cur_files.items():
        if rel not in unsynced and rel not in new_synced:
            new_synced[rel] = mt

    def _safe_load_json(fp: Path) -> Any | None:
        try:
            return json.loads(fp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError):
            return None

    # 1. Consensus output takes highest priority
    if "modern_slices/consensus_out.json" in unsynced:
        fp = sdir / "consensus_out.json"
        if _safe_load_json(fp) is not None:
            apply_modern_events_files_to_analysis(safe_id, [fp], preserve_style=True, source_tag="agent_consensus_v10")
            data = load_analysis(safe_id) or data
            new_synced["modern_slices/consensus_out.json"] = unsynced["modern_slices/consensus_out.json"]
            merged_any = True
    # 2. Critic outputs (Half-1 and/or Half-2)
    elif "modern_slices/critic_h1_out.json" in unsynced or "modern_slices/critic_h2_out.json" in unsynced:
        h1_fp = sdir / "critic_h1_out.json"
        h2_fp = sdir / "critic_h2_out.json"
        if "modern_slices/critic_h1_out.json" in unsynced:
            parsed = _safe_load_json(h1_fp)
            if parsed is not None:
                evs = parsed.get("events", []) if isinstance(parsed, dict) else (parsed if isinstance(parsed, list) else [])
                data, cnt = merge_range_events_into_analysis(
                    data, evs, start_measure=1, end_measure=mid_m, source_tag="agent_critic_h1_live"
                )
                if cnt > 0:
                    new_synced["modern_slices/critic_h1_out.json"] = unsynced["modern_slices/critic_h1_out.json"]
                    merged_any = True
        if "modern_slices/critic_h2_out.json" in unsynced:
            parsed = _safe_load_json(h2_fp)
            if parsed is not None:
                evs = parsed.get("events", []) if isinstance(parsed, dict) else (parsed if isinstance(parsed, list) else [])
                data, cnt = merge_range_events_into_analysis(
                    data, evs, start_measure=min(total_m, mid_m + 1), end_measure=total_m, source_tag="agent_critic_h2_live"
                )
                if cnt > 0:
                    new_synced["modern_slices/critic_h2_out.json"] = unsynced["modern_slices/critic_h2_out.json"]
                    merged_any = True
    # 3. Stage-1 slices (skip if critic_h1/h2/consensus already newer than the slice)
    else:
        critic_latest = max(
            [cur_files.get("modern_slices/consensus_out.json", 0.0),
             cur_files.get("modern_slices/critic_h1_out.json", 0.0),
             cur_files.get("modern_slices/critic_h2_out.json", 0.0)],
        )
        for rel in sorted(k for k in unsynced if k.startswith("modern_slices/slice_") and k.endswith("_out.json")):
            if unsynced[rel] <= critic_latest:
                new_synced[rel] = unsynced[rel]
                continue
            fp = store_dir / rel
            parsed = _safe_load_json(fp)
            if parsed is None:
                continue
            evs = parsed.get("events", []) if isinstance(parsed, dict) else (parsed if isinstance(parsed, list) else [])
            s_m, e_m = _parse_slice_measure_bounds(sdir, fp)
            data, cnt = merge_range_events_into_analysis(
                data, evs, start_measure=s_m, end_measure=e_m, source_tag="agent_live_slice"
            )
            if cnt > 0:
                new_synced[rel] = unsynced[rel]
                merged_any = True

    if merged_any:
        data["_live_synced_files"] = new_synced
        save_analysis(data)

    # 4. Independent Form Analysis JSON (can land in parallel at any time)
    if "agent_form.json" in unsynced:
        form_fp = store_dir / "agent_form.json"
        if _safe_load_json(form_fp) is not None:
            apply_form_file_to_analysis(safe_id, form_fp)
            data = load_analysis(safe_id) or data
            new_synced["agent_form.json"] = unsynced["agent_form.json"]
            data["_live_synced_files"] = new_synced
            save_analysis(data)
            merged_any = True

    # 5. Commentary JSON (independent layer, can land at any time)
    if "agent_commentary.json" in unsynced:
        comm_fp = store_dir / "agent_commentary.json"
        if _safe_load_json(comm_fp) is not None:
            apply_commentary_file_to_analysis(safe_id, comm_fp)
            data = load_analysis(safe_id) or data
            new_synced["agent_commentary.json"] = unsynced["agent_commentary.json"]
            data["_live_synced_files"] = new_synced
            save_analysis(data)
            merged_any = True

    new_mtime = float(h_fp.stat().st_mtime)
    return {
        "merged": merged_any,
        "mtime": new_mtime,
        "live_status": _describe_live_progress(store_dir, data),
        "analysis": data,
    }


def apply_critic_events_to_analysis(analysis_id: str, slices_dir: Path) -> dict[str, Any]:
    """Ingest Stage-2 sequential critic outputs (`critic_h1_out.json` + `critic_h2_out.json`, or `consensus_out.json`)."""
    cons = slices_dir / "consensus_out.json"
    if cons.is_file():
        return apply_modern_events_files_to_analysis(analysis_id, [cons], preserve_style=True, source_tag="agent_consensus_v10")
    h1 = slices_dir / "critic_h1_out.json"
    h2 = slices_dir / "critic_h2_out.json"
    files = [p for p in (h1, h2) if p.is_file()]
    if not files:
        raise FileNotFoundError(f"在 {slices_dir} 未找到 critic_h1_out.json / critic_h2_out.json")
    return apply_modern_events_files_to_analysis(analysis_id, files, preserve_style=True, source_tag="agent_two_stage_critic_v10")


def run_consensus_merge_to_analysis(
    analysis_id: str,
    slices_dir: Path,
    run_paths: list[Path],
    *,
    beat_tol: float = 0.55,
) -> dict[str, Any]:
    """Deterministically fuse >=3 blind runs via merge_multiview_consensus() and write back to NoteLens."""
    sal_p = slices_dir / "acoustic_salience.json"
    if not sal_p.is_file():
        raise FileNotFoundError(f"缺少声学显着度文件: {sal_p}")
    sal_bundle = json.loads(sal_p.read_text(encoding="utf-8"))
    runs: dict[str, list[dict[str, Any]]] = {}
    for idx, rp in enumerate(run_paths, 1):
        evs: list[dict[str, Any]] = []
        if rp.is_dir():
            for jf in sorted(rp.glob("*.json")):
                raw = json.loads(jf.read_text(encoding="utf-8"))
                evs.extend(raw.get("events", []) if isinstance(raw, dict) else (raw if isinstance(raw, list) else []))
        elif rp.is_file():
            raw = json.loads(rp.read_text(encoding="utf-8"))
            evs.extend(raw.get("events", []) if isinstance(raw, dict) else (raw if isinstance(raw, list) else []))
        else:
            raise FileNotFoundError(f"找不到视角文件/目录: {rp}")
        runs[f"view_{idx}"] = [e for e in evs if isinstance(e, dict)]

    merged = merge_multiview_consensus(runs, sal_bundle, beat_tol=beat_tol)
    out_p = slices_dir / "consensus_out.json"
    out_p.write_text(json.dumps({"events": merged}, ensure_ascii=False, indent=2), encoding="utf-8")
    res = apply_modern_events_files_to_analysis(analysis_id, [out_p], preserve_style=True, source_tag="agent_consensus_v10")
    res["consensus_path"] = str(out_p)
    res["views_merged"] = len(runs)
    return res


def merge_modern_events_into_analysis(
    data: dict[str, Any],
    raw_events_in: list[dict[str, Any]],
    *,
    start_measure: int | None = None,
    end_measure: int | None = None,
) -> tuple[dict[str, Any], int]:
    """Merge a batch of modern {"measure", "beat", "chord_symbol", "is_scale"} events into analysis.

    Only replaces existing events within [start_measure, end_measure] (or the min..max measures
    covered by raw_events_in when bounds are omitted), so web-LLM batches can be pasted one by one
    without wiping earlier or later measures.
    """
    meta = data.get("score_meta") or {}
    measures = meta.get("measures") or []
    m_by_idx = {int(m["index"]): m for m in measures}
    total_qb = float(meta.get("total_qb") or 0.0)
    key_segs = data.get("key_segments") or [
        {
            "start_measure": 1, "end_measure": len(measures),
            "start_qb": 0.0, "end_qb": total_qb,
            "local_key": meta.get("initial_key_name") or "C major",
            "key_pc": int(meta.get("initial_key_pc") or 0),
            "key_mode": str(meta.get("initial_mode") or "major"),
        }
    ]

    new_items: list[dict[str, Any]] = []
    for ev in raw_events_in:
        if not isinstance(ev, dict) or not ev.get("chord_symbol"):
            continue
        mi_raw = ev.get("measure", ev.get("measure_index"))
        if mi_raw is None:
            continue
        try:
            mi = int(mi_raw)
        except (TypeError, ValueError):
            continue
        if mi not in m_by_idx:
            continue
        b = max(1.0, float(ev.get("beat", ev.get("beat_in_measure", 1.0))))
        mm = m_by_idx[mi]
        q = round(float(mm["onset_qb"]) + (b - 1.0), 4)
        sym = str(ev["chord_symbol"]).strip()
        is_scale = bool(ev.get("is_scale", False)) or sym.startswith("[")
        new_items.append({
            "measure_index": mi,
            "beat_in_measure": b,
            "onset_qb": q,
            "chord_symbol": sym,
            "is_scale": is_scale,
        })
    if not new_items:
        raise ValueError("未在 events 列表中解析到有效的现代和声事件")

    m_lo = int(start_measure) if start_measure is not None else min(it["measure_index"] for it in new_items)
    m_hi = int(end_measure) if end_measure is not None else max(it["measure_index"] for it in new_items)
    if m_lo not in m_by_idx:
        m_lo = min(it["measure_index"] for it in new_items)
    if m_hi not in m_by_idx:
        m_hi = max(it["measure_index"] for it in new_items)
    q_lo = float(m_by_idx[m_lo]["onset_qb"])
    q_hi = float(m_by_idx[m_hi]["onset_qb"]) + float(m_by_idx[m_hi]["dur_qb"])

    # Keep existing events strictly outside [q_lo, q_hi)
    kept_existing: list[dict[str, Any]] = []
    for ev in (data.get("events") or []):
        oq = float(ev.get("onset_qb") or 0.0)
        if oq < q_lo - 1e-3 or oq >= q_hi - 1e-3:
            sym = str(ev.get("chord_symbol") or "").strip()
            if not sym:
                continue
            kept_existing.append({
                "measure_index": int(ev.get("measure_index") or 1),
                "beat_in_measure": float(ev.get("beat_in_measure") or 1.0),
                "onset_qb": oq,
                "chord_symbol": sym,
                "is_scale": bool(ev.get("quality") == "scale") or sym.startswith("["),
            })

    combined = kept_existing + new_items
    combined.sort(key=lambda x: (x["onset_qb"], x["measure_index"]))
    deduped: list[dict[str, Any]] = []
    for item in combined:
        if deduped and abs(item["onset_qb"] - deduped[-1]["onset_qb"]) < 1e-3:
            deduped[-1] = item
            continue
        if (
            deduped
            and not item["is_scale"]
            and not deduped[-1]["is_scale"]
            and item["chord_symbol"] == deduped[-1]["chord_symbol"]
        ):
            continue
        deduped.append(item)

    def _lookup_key(q_pos: float) -> tuple[str, int, str]:
        for ks in key_segs:
            if float(ks.get("start_qb", 0.0)) - 1e-3 <= q_pos < float(ks.get("end_qb", total_qb + 1.0)) + 1e-3:
                return str(ks.get("local_key") or "C major"), int(ks.get("key_pc") or 0), str(ks.get("key_mode") or "major")
        ks = key_segs[-1]
        return str(ks.get("local_key") or "C major"), int(ks.get("key_pc") or 0), str(ks.get("key_mode") or "major")

    final_raw: list[dict[str, Any]] = []
    scale_cnt = 0
    for idx, item in enumerate(deduped):
        t0 = item["onset_qb"]
        t1 = deduped[idx + 1]["onset_qb"] if idx + 1 < len(deduped) else total_qb
        if t1 <= t0 + 1e-4:
            continue
        lk, kpc, km = _lookup_key(0.5 * (t0 + t1))
        sym = item["chord_symbol"]
        if item["is_scale"]:
            scale_cnt += 1
            final_raw.append({
                "onset_qb": t0, "offset_qb": t1,
                "root_pc": kpc, "bass_pc": kpc, "quality": "scale",
                "local_key": lk, "key_pc": kpc, "key_mode": km,
                "chord_symbol": sym, "roman": sym, "degree": "音阶",
                "tsd": {"group": "color", "label": "音阶"},
                "func_override": "color",
                "source": "agent_full_modern_v2",
            })
        else:
            sym = normalize_chord_symbol(sym)
            p = _parse_modern_symbol_basic(sym)
            r_pc = p["root_pc"] if p else kpc
            b_pc = p["bass_pc"] if p else r_pc
            fam = normalize_quality(p["fam"] if p else "", sym)
            dmap = _MOD_DEG_MIN if km == "minor" else _MOD_DEG_MAJ
            deg = dmap.get((r_pc - kpc) % 12, "I")
            if fam in ("m", "m7", "mMaj7", "m7b5", "dim", "dim7"):
                deg = deg.lower()
            final_raw.append(normalize_harmony_event({
                "onset_qb": t0, "offset_qb": t1,
                "root_pc": r_pc, "bass_pc": b_pc, "quality": fam,
                "local_key": lk, "key_pc": kpc, "key_mode": km,
                "chord_symbol": sym, "roman": deg, "degree": deg,
                "tsd": {"group": "T", "label": ""},
                "source": "agent_full_modern_v2",
                "audited": True,
            }))

    annotated = _annotate_measure_positions(final_raw, measures)
    updated = dict(data)
    updated["style"] = "modern"
    updated["engine"] = "agent_full_modern_v2"
    updated["engine_used"] = "agent_full_modern_v2"
    updated["agent_audited"] = True
    updated["raw_events"] = annotated
    updated["pp_events"] = annotated
    updated["pre_viterbi_events"] = annotated
    updated["events"] = annotated
    updated["stats"] = {
        **(data.get("stats") or {}),
        "events_count": len(annotated),
        "scale_color_bars": scale_cnt,
    }
    return updated, len(new_items)


def build_web_llm_batches(
    analysis: dict[str, Any],
    full_dossier: str,
    *,
    modern_slices: list[dict[str, Any]] | None = None,
    max_chars: int = 11500,
) -> list[dict[str, Any]]:
    """Split Way-2 free web-LLM copy-paste prompts into safe <=11.5k-char batches so long scores
    never hit web chat paste/output limits and always match the expected JSON return format."""
    is_classical = str(analysis.get("style") or "classical").strip().lower() in ("classical", "romantic")
    batches: list[dict[str, Any]] = []

    if not is_classical and modern_slices:
        sys_prompt = MODERN_FULL_SCORE_SYSTEM_PROMPT.strip()
        raw_chunks: list[tuple[int, int, str]] = []
        for s in modern_slices:
            sp = Path(str(s["input_path"]))
            if not sp.is_file():
                continue
            txt = sp.read_text(encoding="utf-8", errors="ignore").strip()
            t0, t1 = int(s["start_measure"]), int(s["end_measure"])
            if len(sys_prompt) + 2 + len(txt) <= max_chars:
                raw_chunks.append((t0, t1, f"{sys_prompt}\n\n{txt}"))
                continue
            # Sub-split oversized dense slice by bar blocks while keeping target range accurate
            bar_blocks = re.split(r"(?=\n(?:\[TARGET\]|\[CONTEXT\]) m\.)", txt)
            hdr = bar_blocks[0]
            target_blocks: list[tuple[int, str]] = []
            for blk in bar_blocks[1:]:
                b_str = blk.lstrip("\n")
                m_hit = re.match(r"^\[TARGET\] m\.(\d+)", b_str)
                if m_hit:
                    target_blocks.append((int(m_hit.group(1)), b_str))
            if not target_blocks:
                raw_chunks.append((t0, t1, f"{sys_prompt}\n\n{txt[: max(2000, max_chars - len(sys_prompt) - 64)]}"))
                continue
            budget = max(2500, max_chars - len(sys_prompt) - len(hdr) - 180)
            cur_blks: list[tuple[int, str]] = []
            cur_len = 0
            for mn, b_str in target_blocks:
                if cur_blks and cur_len + len(b_str) + 2 > budget:
                    s_m, e_m = cur_blks[0][0], cur_blks[-1][0]
                    sub_hdr = re.sub(r"TARGET MEASURES TO LABEL:.*", f"TARGET MEASURES TO LABEL: m.{s_m} through m.{e_m} (inclusive).", hdr)
                    body = sub_hdr + "\n\n" + "\n".join(x[1] for x in cur_blks)
                    raw_chunks.append((s_m, e_m, f"{sys_prompt}\n\n{body}"))
                    cur_blks = []
                    cur_len = 0
                cur_blks.append((mn, b_str))
                cur_len += len(b_str) + 1
            if cur_blks:
                s_m, e_m = cur_blks[0][0], cur_blks[-1][0]
                sub_hdr = re.sub(r"TARGET MEASURES TO LABEL:.*", f"TARGET MEASURES TO LABEL: m.{s_m} through m.{e_m} (inclusive).", hdr)
                body = sub_hdr + "\n\n" + "\n".join(x[1] for x in cur_blks)
                raw_chunks.append((s_m, e_m, f"{sys_prompt}\n\n{body}"))

        total_n = len(raw_chunks)
        for i, (s_m, e_m, text) in enumerate(raw_chunks, start=1):
            batches.append({
                "index": i,
                "total": total_n,
                "label": f"第 {i}/{total_n} 批 · m.{s_m}–m.{e_m}（现代缩谱直出）",
                "start_measure": s_m,
                "end_measure": e_m,
                "expected_format": "events",
                "char_count": len(text),
                "text": text,
            })
        if batches:
            return batches

    # Classical / Romantic (or modern fallback without slices): split CASE dossier into safe <=max_chars batches
    sys_prompt = get_patch_audit_prompt_for_style(analysis.get("style")).strip()
    parts = re.split(r"(?=\n--- CASE #)", full_dossier)
    if len(parts) <= 1:
        parts = re.split(r"(?=\nCASE #)", full_dossier)
    header = parts[0].strip()
    case_blocks = [p.strip() for p in parts[1:] if p.strip()]

    if not case_blocks:
        full_txt = f"{sys_prompt}\n\n{full_dossier.strip()}"
        if len(full_txt) <= max_chars:
            return [{
                "index": 1, "total": 1,
                "label": "第 1/1 批 · 全部摘要",
                "expected_format": "patches",
                "char_count": len(full_txt),
                "text": full_txt,
            }]
        # Chunk plain summary by lines
        lines = full_dossier.strip().splitlines()
        budget = max(2500, max_chars - len(sys_prompt) - 120)
        chunks_txt: list[str] = []
        buf: list[str] = []
        cur_l = 0
        for ln in lines:
            if buf and cur_l + len(ln) + 1 > budget:
                chunks_txt.append(f"{sys_prompt}\n\n" + "\n".join(buf))
                buf = []
                cur_l = 0
            buf.append(ln)
            cur_l += len(ln) + 1
        if buf:
            chunks_txt.append(f"{sys_prompt}\n\n" + "\n".join(buf))
        tot = len(chunks_txt)
        return [{
            "index": i, "total": tot,
            "label": f"第 {i}/{tot} 批 · 摘要分段",
            "expected_format": "patches",
            "char_count": len(t),
            "text": t,
        } for i, t in enumerate(chunks_txt, start=1)]

    budget = max(2500, max_chars - len(sys_prompt) - len(header) - 80)
    grouped: list[list[str]] = []
    cur_g: list[str] = []
    cur_l = 0
    for blk in case_blocks:
        if cur_g and cur_l + len(blk) + 2 > budget:
            grouped.append(cur_g)
            cur_g = []
            cur_l = 0
        cur_g.append(blk)
        cur_l += len(blk) + 2
    if cur_g:
        grouped.append(cur_g)

    tot = len(grouped)
    for i, grp in enumerate(grouped, start=1):
        c_nums = [int(m.group(1)) for b in grp for m in [re.search(r"CASE #(\d+)", b)] if m]
        span_lbl = f"CASE #{c_nums[0]}–#{c_nums[-1]}" if len(c_nums) >= 2 else (f"CASE #{c_nums[0]}" if c_nums else f"分段 {i}")
        text = f"{sys_prompt}\n\n{header}\n\n" + "\n\n".join(grp)
        batches.append({
            "index": i,
            "total": tot,
            "label": f"第 {i}/{tot} 批 · {span_lbl}（疑难复核）",
            "expected_format": "patches",
            "char_count": len(text),
            "text": text,
        })
    return batches


def _resolve_python_exe() -> str:
    portable = PROJECT_ROOT / "runtime" / "python" / "python.exe"
    if portable.is_file():
        return str(portable)
    return sys.executable


def build_step6_agent_handoff_prompt(
    analysis: dict[str, Any],
    mod_path: Path,
    dossier_path: Path,
    *,
    modern_rules_path: Path | None = None,
    modern_slices: list[dict[str, Any]] | None = None,
    compact: bool = True,
) -> str:
    """Write the complete Step 6 task specification to `handoff_task.md` and return the handoff prompt.

    When `compact=True` (default), returns a crisp 3-line launcher pointing the local desktop Agent
    to `handoff_task.md` so the chat input stays clean regardless of score length.
    When `compact=False`, returns the full task specification text directly (also saved to `handoff_task.md`).
    """
    aid = str(analysis["analysis_id"])
    title = str(analysis.get("source_label") or aid)
    xml_path = str(analysis.get("xml_path") or "")
    meta = analysis.get("score_meta") or {}
    total_m = int(meta.get("measures_count") or 0)
    parts_count = int(meta.get("parts_count") or 1)
    comm_out = dossier_path.parent / "agent_commentary.json"
    form_out = dossier_path.parent / "agent_form.json"
    form_dossier_p, form_rules_p = write_form_dossier_files(analysis)
    comm_dossier, _ = write_commentary_context_file(analysis)
    py_exe = _resolve_python_exe()
    proj = str(PROJECT_ROOT)

    is_classical = str(analysis.get("style") or "classical").strip().lower() in ("classical", "romantic")
    default_chunk = 24 if (is_classical and parts_count > 1) else 12
    if modern_rules_path is None or modern_slices is None:
        modern_rules_path, modern_slices = write_modern_full_score_slices(analysis, chunk_bars=default_chunk)

    slices_dir = modern_rules_path.parent
    macro_ov = slices_dir / "macro_overview.txt"
    h1_pkt = slices_dir / "critic_h1.txt"
    h1_out = slices_dir / "critic_h1_out.json"
    h2_pkt = slices_dir / "critic_h2.txt"
    h2_out = slices_dir / "critic_h2_out.json"
    mid_m = max(1, (total_m + 1) // 2)

    slice_lines = "\n".join(
        f"   - S{s['index']:02d}（m.{s['start_measure']}–m.{s['end_measure']}）：读 `{s['input_path']}` → 写 `{s['output_path']}`"
        for s in (modern_slices or [])
    )
    n_sl = len(modern_slices or [])
    parallel_hint = (
        f"（共 {n_sl} 个带重叠上下文的声学对位切片，建议并行启动子代理同时精算）"
        if n_sl > 1
        else "（共 1 段全谱切片，单次精算即可）"
    )

    if is_classical:
        mode_title = "古典与浪漫模式 · 全谱对位声学切片 + 序列两段全局终审"
        ev_schema = '{"events": [{"measure": 1, "beat": 1.0, "local_key": "F major", "symbol": "F", "roman": "I", "commentary": "简短中文和声说明"}]}'
        s1_focus = (
            "结合声学色度 `TOP3`、`nov` 变化率（不计强弱记号）、横向 `[VOICE-LEADING]` 声部进行与自动标签"
            "（`<APP_RESOLVED_CHORD>`、`<PEDAL_SUS_ADD2>`、`<PEDAL_CT_DIM>`、`<UPPER_TRIAD_OVER_CHROM_BASS>`、"
            "`<CROSS_BAR_ACC_DROP>`/`<OMR_REPAIRED_B1>`、`<MEL_ARPEG>`、`<PC_VANISHED_AT_B1>`、`[NO_3RD]`、`[UNISON_ONLY]`）"
            "输出标准规范和弦与罗马级数。"
        )
        s2_focus = (
            "保护确定性对位/持续音标签结果，回收低 `fit%` 或漏检拍位（核查 `[UNVOTED_SHIFT]` 与 `[RES_TOP3@bX.5]`），"
            "剪除低变化率单票/经过低音误拆，**把阶段一误切的 1–2 小节离调短段回并入当前 `local_key` 并改写为副属/副导级数（≥ 4 小节或明确新调终止才算转调）**，"
            "并利用 `[HALF1_PARALLEL_FINAL]` 与 `[移调模进]` 对齐再现部与模进链。"
        )
    else:
        mode_title = "现代与综合模式 · 结构缩谱声学切片 + 序列两段全局终审"
        ev_schema = '{"events": [{"measure": 1, "beat": 1.0, "chord_symbol": "Emaj9", "is_scale": false}]}'
        s1_focus = (
            "结合 `CORE[...]` 去经过音、`LH/RH`、`↳ARP↑`、`ACOUSTIC_TOP`（不计强弱记号）、`next_m_bass`、"
            "`[OPEN_5TH_DRONE]`、`<HAND_CROSS>`、`<BASS_ANTICIPATION_TO_NEXT_BAR>` 与 `[PENTATONIC]`/`[OSTINATO_DIATONIC]` "
            "输出完整单一现代和弦名与纯音阶色彩场。"
        )
        s2_focus = (
            "重点核查 `[OPEN_5TH_DRONE]`、持续音上三和弦与 `sus4` 区分、`<HAND_CROSS>` 声位归属、跨切片重复去重、"
            "经过音误拆，并利用 `[HALF1_PARALLEL_FINAL]` 与 `[移调模进]` 对齐平行乐句。"
        )

    opt_consensus = (
        f"\n【可选 · 大型总谱高精度三视角共识档】\n"
        f"如需在大型多声部总谱上进一步压低波动，可独立跑 3 组视角后运行确定性共识合并（零大模型开销）：\n"
        f'  $env:PYTHONUTF8=1; $env:PYTHONPATH="{proj}"; & "{py_exe}" -m app.step6_harmony.agent_cli merge-consensus {aid} "{slices_dir}" <run1> <run2> <run3>\n'
        if parts_count > 1
        else ""
    )

    full_task_md = (
        f"# NoteLens 第 6 步任务书：{mode_title} + 独立曲式精算\n\n"
        f"- 作品：`{title}`（共 {total_m} 小节 / {parts_count} 轨，`analysis_id={aid}`）\n"
        f"- 原始只读 MusicXML：`{xml_path}`\n"
        f"- 工作目录：`{dossier_path.parent}`\n\n"
        f"## 背景：NoteLens 运作方式与本套和声/曲式设计\n"
        f"1. **NoteLens 流水线与实时同步**：\n"
        f"   - 第 1–5 步负责总谱切页、谱表定位（`step3_page_layout.json`）与光学乐谱识别（OMR），输出标准 MusicXML（也可直接导入外部 MusicXML）。\n"
        f"   - 第 6 步运行本地服务并持续监听本工作目录：每写完一个分片 `slice_*_out.json`、曲式 `agent_form.json`、终审 `critic_h1/h2_out.json` 或解说 `agent_commentary.json`，软件界面都会自动增量刷新，用户能实时看到进度。\n"
        f"   - 阶段三执行 `set-commentary` 后，后端会自动结合核定和声、锁定曲式与第 3 步高清原谱切图，按体裁自动切换古典学术模板或流行乐队模板，导出六段式分析报告 `report/analysis_report.{{html,md,pdf}}`（含第六部分自动筛出的高风险位置清单）。\n"
        f"2. **和声分析方法与实测表现**：\n"
        f"   - 预处理已修复分奏 0 时值漏音并完成移调乐器实音换算，声学色度计算完全忽略强弱记号（`pp/ff` 不加权），按实音时值与声部结构输出每拍 `TOP3`、`nov` 变化率与横向 `[VOICE-LEADING]`。\n"
        f"   - 采用「短切片重叠并行初算 → 上下半部顺序全局终审」架构：Half-2 自动注入 Half-1 核定平行映射 `[HALF1_PARALLEL_FINAL]` 与移调模进，对齐再现部并保护确定性对位/持续音/OMR 修补标签。\n"
        f"   - 管弦总谱与印象派钢琴盲测去转位准确率均达 90%+；多声部大型总谱还可运行 3 组视角后调用 `merge-consensus` 做确定性共识降噪。\n"
        f"3. **曲式分析方法与实测表现**：\n"
        f"   - 消融实验证实上游和声噪声会拖累曲式边界判定，因此曲式分析与阶段一和声解耦并行，只基于 MusicXML 原始音高与织体计算常数移调皮尔逊自相似矩阵（TI-SSM）、Foote 新奇度、持续音、终止叠入与合并小节（见 `form_dossier.txt`）。\n"
        f"   - 跨体裁盲测与反记忆手术实测：体裁判断 5/5，宏观边界 F1@±1 为 98.7%–100%，细粒度边界 F1@±1 为 95.3%–97.5%。`set-form` 写回后曲式即锁定，阶段三解说与报告统一沿用。\n"
        f"4. **联网参考与执行边界**：\n"
        f"   - **允许联网查学术论文作宏观参考（严禁低质来源）**：遇到知名作品或学界有惯例的曲式/和声争议，可联网查阅同行评议期刊、音乐学院教材、硕博论文或权威专著（如 JSTOR / Music Theory Online / 学术数据库）获取宏观架构与调性大纲；严禁采信无出处问答帖、营销号、吉他/弹唱和弦站或未经核实的视频标注。\n"
        f"   - **实音优先、严禁照抄**：论文仅作大致方向校验，不得照搬其中的小节号或和弦序列；所有判断须逐段核对本地切片、TI-SSM 特征与只读 MusicXML 实音，遇到版本差异、弱起/反复拆拍偏移、移调、删节改编或论文笔误时，一律以当前乐谱实音为准。\n"
        f"   - **文件边界**：不修改原始 MusicXML 与软件源码，只向本目录写出约定 JSON 并运行下列 `agent_cli` 命令写回。\n\n"
        f"## 独立并行：曲式结构精算（不依赖上游和声，建议与阶段一切片同时并行启动）\n"
        f"0a. 读取曲式特征底稿（常数移调皮尔逊 TI-SSM、持续音、叠入与合并小节标记）：`{form_dossier_p}`\n"
        f"0b. 读取曲式精算规范与 JSON 模板：`{form_rules_p}`，必要时核查原始只读 MusicXML 候选叠入/合并小节实音，将宏观与细粒度曲式写入：`{form_out}`\n"
        f"0c. 写完后运行下面命令立即同步至 NoteLens（并锁定供阶段三解说沿用）：\n"
        f'   $env:PYTHONUTF8=1; $env:PYTHONPATH="{proj}"; & "{py_exe}" -m app.step6_harmony.agent_cli set-form {aid} "{form_out}"\n\n'
        f"## 阶段一：宏观总览 + 分片初算 {parallel_hint}\n"
        f"1. 先通读全曲宏观缩谱与平行/模进表：`{macro_ov}`\n"
        f"2. 读取和声分析与规范说明：`{modern_rules_path}`\n"
        f"3. 逐段读取下方切片（仅输出 TARGET MEASURES 区间），{s1_focus}\n"
        f"   JSON 格式：`{ev_schema}`\n"
        f"{slice_lines}\n\n"
        f"## 阶段二：序列两段式全局自洽终审（Half-1 m.1–{mid_m} → Half-2 m.{mid_m + 1}–{total_m}）\n"
        f"4. 阶段一全部切片写完后，先生成上半部终审包：\n"
        f'   $env:PYTHONUTF8=1; $env:PYTHONPATH="{proj}"; & "{py_exe}" -m app.step6_harmony.agent_cli build-critic-packet {aid} "{slices_dir}" --half 1\n'
        f"5. 读取 `{h1_pkt}`，{s2_focus}\n"
        f"   将上半部（m.1–m.{mid_m}）终审结果写入 `{h1_out}`。\n"
        f"6. 生成下半部终审包（会自动把 `{h1_out}` 按平行乐句映射注入为 `[HALF1_PARALLEL_FINAL]`）：\n"
        f'   $env:PYTHONUTF8=1; $env:PYTHONPATH="{proj}"; & "{py_exe}" -m app.step6_harmony.agent_cli build-critic-packet {aid} "{slices_dir}" --half 2\n'
        f"7. 读取 `{h2_pkt}`，按前半段平行对齐与全曲一致性完成下半部（m.{mid_m + 1}–m.{total_m}）终审，写入 `{h2_out}`。\n"
        f"8. 运行下面命令写回 NoteLens（自动规范化级数/性质并刷新阶段三解说底稿）：\n"
        f'   $env:PYTHONUTF8=1; $env:PYTHONPATH="{proj}"; & "{py_exe}" -m app.step6_harmony.agent_cli set-critic-events {aid} "{slices_dir}"\n'
        f"{opt_consensus}\n"
        f"## 阶段三：三层中文和声解说与联合分析报告导出\n"
        f"9. 读取阶段二刷新后的核定和声脉络底稿（已自动注入独立曲式边界）：`{comm_dossier}`\n"
        f"10. 按平实陈述、只讲和声动作与声部运动的规范生成 JSON 写入：`{comm_out}`\n"
        f"11. 运行下面命令写回 NoteLens（实时同步界面，并自动生成含原谱切图、谱下和声对齐与第六部分高风险位置清单的 HTML / Markdown / PDF 分析报告）：\n"
        f'   $env:PYTHONUTF8=1; $env:PYTHONPATH="{proj}"; & "{py_exe}" -m app.step6_harmony.agent_cli set-commentary {aid} "{comm_out}"\n'
    )

    task_md_path = dossier_path.parent / "handoff_task.md"
    task_md_path.parent.mkdir(parents=True, exist_ok=True)
    task_md_path.write_text(full_task_md, encoding="utf-8")

    if not compact:
        return full_task_md

    return (
        f"请读取并严格按任务书执行 NoteLens 第 6 步【{mode_title} + 独立曲式精算】全部步骤"
        f"（作品：{title}，{total_m} 小节 / {parts_count} 轨，analysis_id={aid}）：\n"
        f"`{task_md_path}`\n"
        f"请按其中顺序完成（0 独立曲式精算与阶段一 {n_sl} 个切片并行 → 阶段二两段全局终审 → 阶段三解说写回并自动生成 HTML / Markdown / PDF 分析报告），全部写回后告知结果。"
    )


def apply_keys_file_to_analysis(analysis_id: str, keys_file: Path) -> dict[str, Any]:
    """Stage 1 CLI: replace local-key segments, re-run Round 3B + Viterbi, and refresh audit_dossier.txt."""
    data = load_analysis(analysis_id)
    if not data:
        raise FileNotFoundError(f"和声分析记录不存在: {analysis_id}")
    xml_p = Path(str(data.get("xml_path") or ""))
    raw_text = keys_file.read_text(encoding="utf-8")
    parsed = json.loads(raw_text)
    if isinstance(parsed, dict) and isinstance(parsed.get("key_segments"), list):
        segs = parsed["key_segments"]
    elif isinstance(parsed, list):
        segs = parsed
    else:
        raise ValueError("JSON 中缺少 key_segments 列表")

    updated = replace_key_segments(data, xml_p, segs)
    save_analysis(updated)
    # Refresh both summary files so Stage 2 immediately sees the new keys & new suspicious spans!
    mod_p, _ = write_modulation_summary_file(updated)
    dos_p, _ = write_audit_dossier_file(updated)
    return {
        "analysis_id": analysis_id,
        "key_segments_count": len(updated.get("key_segments") or []),
        "key_segments": [
            f"m.{s['start_measure']}-{s['end_measure']}:{s['local_key']}"
            for s in (updated.get("key_segments") or [])
        ],
        "total_events": len(updated.get("events") or []),
        "refreshed_suspicious_count": len(updated.get("suspicious_spans") or []),
        "modulation_summary_path": str(mod_p),
        "dossier_path": str(dos_p),
    }


def apply_patch_file_to_analysis(analysis_id: str, patch_file: Path) -> dict[str, Any]:
    """Stage 2 CLI: read a JSON patch file written by an external Agent and apply it to harmony.json."""
    data = load_analysis(analysis_id)
    if not data:
        raise FileNotFoundError(f"和声分析记录不存在: {analysis_id}")
    xml_p = Path(str(data.get("xml_path") or ""))
    raw_text = patch_file.read_text(encoding="utf-8")

    # Support {"key_segments": [...], "key_edits": [...], "patches": [...]} or plain JSON array [...]
    key_segments: list[dict[str, Any]] = []
    key_edits: list[dict[str, Any]] = []
    patches: list[dict[str, Any]] = []
    try:
        parsed = json.loads(raw_text)
        if isinstance(parsed, dict):
            if isinstance(parsed.get("key_segments"), list):
                key_segments = [x for x in parsed["key_segments"] if isinstance(x, dict)]
            if isinstance(parsed.get("key_edits"), list):
                key_edits = [x for x in parsed["key_edits"] if isinstance(x, dict)]
            if isinstance(parsed.get("patches"), list):
                patches = [x for x in parsed["patches"] if isinstance(x, dict)]
        elif isinstance(parsed, list):
            patches = [x for x in parsed if isinstance(x, dict)]
    except Exception:
        patches = parse_llm_patch_json(raw_text)

    updated = data
    key_applied = 0
    if key_segments:
        updated = replace_key_segments(updated, xml_p, key_segments)
        key_applied += len(key_segments)
    for ke in key_edits:
        if "seg_index" in ke and ke.get("key_tonic"):
            updated = apply_key_edit(
                updated,
                xml_p,
                seg_index=int(ke["seg_index"]),
                key_tonic=str(ke["key_tonic"]),
                key_mode=str(ke.get("key_mode") or "major"),
            )
            key_applied += 1

    if patches:
        updated = apply_patches_to_analysis(updated, xml_p, patches)

    save_analysis(updated)
    return {
        "analysis_id": analysis_id,
        "key_edits_applied": key_applied,
        "chord_patches_applied": len(patches),
        "total_events": len(updated.get("events") or []),
        "remaining_suspicious": len(updated.get("suspicious_spans") or []),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NoteLens Step 6 Harmony 2-Stage External Agent CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare", help="Export both Stage-1 modulation summary and Stage-2 +/-4 bar dossier")
    p_prep.add_argument("analysis_id")

    p_keys = sub.add_parser("set-keys", help="Stage 1: apply full key_segments, re-run Round 3B, refresh Stage-2 dossier")
    p_keys.add_argument("analysis_id")
    p_keys.add_argument("keys_file")

    p_dos = sub.add_parser("dossier", help="Export Stage-2 +/-4 bar audit dossier to disk")
    p_dos.add_argument("analysis_id")

    p_app = sub.add_parser("apply", help="Stage 2 (Classical): apply Agent JSON patch file back to harmony.json")
    p_app.add_argument("analysis_id")
    p_app.add_argument("patch_file")

    p_mod = sub.add_parser(
        "set-modern-events",
        help="Stage 1/2 Full-Score: ingest Agent-generated harmony JSON file(s) or slices dir",
    )
    p_mod.add_argument("analysis_id")
    p_mod.add_argument("event_paths", nargs="+")

    p_cpkt = sub.add_parser(
        "build-critic-packet",
        help="Stage 2 Sequential Critic: build Half-1 or Half-2 global self-consistency packet",
    )
    p_cpkt.add_argument("analysis_id")
    p_cpkt.add_argument("slices_dir")
    p_cpkt.add_argument("--half", type=int, choices=[1, 2], required=True)

    p_cevs = sub.add_parser(
        "set-critic-events",
        help="Stage 2 Sequential Critic: ingest critic_h1_out.json + critic_h2_out.json into NoteLens",
    )
    p_cevs.add_argument("analysis_id")
    p_cevs.add_argument("slices_dir")

    p_cons = sub.add_parser(
        "merge-consensus",
        help="High-Precision Deterministic 3-View Consensus: fuse >=3 blind runs and write back to NoteLens",
    )
    p_cons.add_argument("analysis_id")
    p_cons.add_argument("slices_dir")
    p_cons.add_argument("run_paths", nargs="+")
    p_cons.add_argument("--beat-tol", type=float, default=0.55)

    p_form = sub.add_parser("set-form", help="Independent Form: attach macro+fine form JSON to harmony.json")
    p_form.add_argument("analysis_id")
    p_form.add_argument("form_file")

    p_comm = sub.add_parser("set-commentary", help="Stage 3: attach 3-layer harmonic commentary JSON to harmony.json")
    p_comm.add_argument("analysis_id")
    p_comm.add_argument("commentary_file")

    p_rep = sub.add_parser("export-report", help="Export integrated Harmony & Form report (HTML / Markdown / PDF)")
    p_rep.add_argument("analysis_id")
    p_rep.add_argument("--no-pdf", action="store_true")

    p_live = sub.add_parser("sync-live", help="Incrementally merge any newly written form/slice/critic/commentary JSON into harmony.json")
    p_live.add_argument("analysis_id")

    args = parser.parse_args(argv)
    if args.cmd == "prepare":
        data = load_analysis(args.analysis_id)
        if not data:
            print(json.dumps({"ok": False, "error": "analysis not found"}, ensure_ascii=False))
            return 1
        mp, _ = write_modulation_summary_file(data)
        dp, _ = write_audit_dossier_file(data)
        fp_dos, fp_rul = write_form_dossier_files(data)
        cp, _ = write_commentary_context_file(data)
        is_cls = str(data.get("style") or "classical").strip().lower() in ("classical", "romantic")
        parts_n = int((data.get("score_meta") or {}).get("parts_count") or 1)
        mrp, msl = write_modern_full_score_slices(data, chunk_bars=(24 if (is_cls and parts_n > 1) else 12))
        extra = {
            "form_dossier_path": str(fp_dos),
            "form_rules_path": str(fp_rul),
            "modern_rules_path": str(mrp),
            "modern_slices": msl,
        }
        print(json.dumps({
            "ok": True,
            "modulation_summary_path": str(mp),
            "dossier_path": str(dp),
            "commentary_dossier_path": str(cp),
            **extra,
        }, ensure_ascii=False))
        return 0

    if args.cmd == "set-keys":
        res = apply_keys_file_to_analysis(args.analysis_id, Path(args.keys_file))
        print(json.dumps({"ok": True, **res}, ensure_ascii=False))
        return 0

    if args.cmd == "dossier":
        data = load_analysis(args.analysis_id)
        if not data:
            print(json.dumps({"ok": False, "error": "analysis not found"}, ensure_ascii=False))
            return 1
        dp, _ = write_audit_dossier_file(data)
        print(json.dumps({"ok": True, "dossier_path": str(dp)}, ensure_ascii=False))
        return 0

    if args.cmd == "apply":
        res = apply_patch_file_to_analysis(args.analysis_id, Path(args.patch_file))
        # Refresh commentary dossier automatically so Stage 3 sees the patched chords
        updated_after = load_analysis(args.analysis_id)
        if updated_after:
            write_commentary_context_file(updated_after)
        print(json.dumps({"ok": True, **res}, ensure_ascii=False))
        return 0

    if args.cmd == "set-modern-events":
        res = apply_modern_events_files_to_analysis(args.analysis_id, [Path(x) for x in args.event_paths])
        print(json.dumps({"ok": True, **res}, ensure_ascii=False))
        return 0

    if args.cmd == "build-critic-packet":
        data = load_analysis(args.analysis_id)
        if not data:
            print(json.dumps({"ok": False, "error": "analysis not found"}, ensure_ascii=False))
            return 1
        res = build_sequential_critic_packet(
            Path(args.slices_dir),
            half=int(args.half),
            style=str(data.get("style") or "classical"),
            bachi_events=data.get("raw_events") or data.get("events") or [],
        )
        print(json.dumps({"ok": True, **res}, ensure_ascii=False))
        return 0

    if args.cmd == "set-critic-events":
        res = apply_critic_events_to_analysis(args.analysis_id, Path(args.slices_dir))
        print(json.dumps({"ok": True, **res}, ensure_ascii=False))
        return 0

    if args.cmd == "merge-consensus":
        res = run_consensus_merge_to_analysis(
            args.analysis_id,
            Path(args.slices_dir),
            [Path(x) for x in args.run_paths],
            beat_tol=float(args.beat_tol),
        )
        print(json.dumps({"ok": True, **res}, ensure_ascii=False))
        return 0

    if args.cmd == "set-form":
        res = apply_form_file_to_analysis(args.analysis_id, Path(args.form_file))
        print(json.dumps({"ok": True, **res}, ensure_ascii=False))
        return 0

    if args.cmd == "set-commentary":
        res = apply_commentary_file_to_analysis(args.analysis_id, Path(args.commentary_file))
        print(json.dumps({"ok": True, **res}, ensure_ascii=False))
        return 0

    if args.cmd == "export-report":
        from app.step6_harmony.report_exporter import export_step6_analysis_report
        data = load_analysis(args.analysis_id)
        if not data:
            print(json.dumps({"ok": False, "error": "analysis not found"}, ensure_ascii=False))
            return 1
        res = export_step6_analysis_report(data, build_pdf=not bool(args.no_pdf))
        data["report_meta"] = res
        save_analysis(data)
        print(json.dumps({"ok": True, **res}, ensure_ascii=False))
        return 0

    if args.cmd == "sync-live":
        res = sync_live_agent_outputs(args.analysis_id)
        print(json.dumps({
            "ok": True,
            "merged": res["merged"],
            "mtime": res["mtime"],
            "live_status": res["live_status"],
            "total_events": len((res.get("analysis") or {}).get("events") or []),
        }, ensure_ascii=False))
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
