---
name: notelens-workbuddy
description: 面向 WorkBuddy + DeepSeek（及国内多模态桌面客户端）的高精度、防死循环 NoteLens 乐谱转录技能。自动跳过纯空白休止窗口，先用跨声部纵向拍号对照条锁定整页拍号基准，再用 <=920px 近方形单图微距锚点配合 Copista-28m 骨架改稿与硬熔断校验。
display_name: "NoteLens 乐谱高精度转录（WorkBuddy / DeepSeek 版）"
category: Music
---

## Resume and final review (applies to every profile)
Use the interpreter and paths from the generated command (on macOS/Linux use the active environment and colon-separated PYTHONPATH). All parallel counts are optional. Use serial execution at any size if needed. A prepared run resumes with status --brief, without re-preparing. Prioritize first_required_retry, then first_pending. Correct local warnings and continue until all windows are present.
Read each clean image before comparing the draft. Inspect meter_strips and key_clef_summary against the page. Write the verified time_sig on the first bar of EVERY window and every change. Use attributes_changes with staff, at_event_idx=0 and fifths for key changes. Check tuplets, accidentals, cue notes, multirests, dots, ties and slurs separately. Preserve genuine pickups and free passages. Never force a fit by changing notes, inventing meters or hiding barlines. Resolve first_quality_repair from the original. If a grid is wrong, fix Step 3 once, prepare again and reread renumbered windows. When evidence is insufficient report the exact unresolved window and preserve progress.

For pages containing notes write a UTF-8 JSON object following evidence_schema, keyed by window number as a string. Each sounding window requires one sounding bar m, its meter, a specific detail including a pitch or beat number, the whole window's marks categories and key_changes (ordered fifths). Use verified_absent=true only after checking both margins, and free_reason for free meter. For rest-only pages use a detailed note. Generic checklists are rejected.

Before compile, after all saves and patches, run marks-review --run-dir "<run_dir>". Verify the page and its windows visually against saved_marks, including all printed musical words, technique and articulation, dynamics, wedges, slurs, and suspicious rests. Correct omissions via save, then refresh marks-review. Confirm each visually checked page with --confirm PAGE --token TOKEN --evidence "<page-review.json>". A changed page must be checked again. Never auto-confirm. Compile only once ready_to_compile is true and remaining checks are complete. Report residual warnings as draft issues.

# NoteLens · WorkBuddy + DeepSeek 高精度防循环识谱协议

本技能驱动 NoteLens 主引擎（`app.agent_step4_cli`），覆盖交响总谱、钢琴大谱表、合唱声乐、吉他/贝斯 TAB 与架子鼓。

## 运行环境（零硬编码）

切换到用户指定的 `<PROJECT_ROOT>`，使用便携 Python `"<PROJECT_ROOT>\runtime\python\python.exe"`，环境变量 `PYTHONUTF8=1`、`PYTHONPATH=<PROJECT_ROOT>;<PROJECT_ROOT>\vendor\copisteria\src`。

## 全局红线（机械执行，禁止发散）

1. **禁止写脚本、批量开图与搜谱**：不读 `.py` 源码、不写裁图/校验脚本、不批量提前开图、不从历史 run 目录复制 `agent_windows/*.json`；遇到真正陌生的外语音乐术语或现代特殊演奏法记号时，**允许联网仅查其通用乐理定义与 MusicXML 写法（同一术语/记号至多查 1 次，查清后跨页复用，勿对常见术语搜索，也不得围绕同一疑点连续翻查）**，**严禁联网搜索当前作品原谱/MIDI/录音，严禁凭作曲家风格或作品记忆臆测谱面**。
2. **严格串行单窗 + 快慢分流（不限时、禁写循环批量保存）**：每次只做 1 窗（读 `prompt_path` → 看 `view_image_path` 及附带 `macro_views` → 覆写 `_tmp_win.json` → 调 `save`），跳过已有 `out_path` 的自动休止窗；不写长段汇报，遇客户端轮次上限暂停后等用户回复「继续」再调 `status` 续跑。**控时提效靠快慢分流而非偷步**：Step 2b 与 `set-meters` 直接看系统已生成的 `left_strip_image` / `meter_strips`，对青色 `high` 票无矛盾直接锁，**禁在前两步反复 `vision_crop` 消耗步数**；第 3 步标有 `✅ 底稿已恰好满拍` 且无超/欠拍告警的干净窗走快车道（看图快检升降号/谱号后直接沿用骨架 1 次过），把精读时间留给 `⚠️ 骨架超/欠拍` 与附带 `overbeat_c` 预检图的疑难窗。**不设硬性时长上限，严禁以时间紧为由写 PowerShell/Python 循环批量 `save`、跳看图或跳过 `review-sheet`**。
3. **三项结构锁定 + 重试上限**：常规五线谱保留底稿的线间音位（字母+八度）与白/黑符头大类，禁删真音凑拍；升降号（`#`/`b`/`bb`/`##`/`♮`）以视觉实读为准（可结合拍子组合、半音阶与调号等正常乐理校验，但**禁止凭作曲家风格或作品记忆臆测谱面**；底稿谱号与原图冲突时直接以原图谱号为准），允许新增漏音与共用符头反向符干低音。单窗硬报错最多 `save` 3 次，软提示最多 2 次，返回 `stop_retrying: true` 立刻切下一窗。
4. **按需 C 档放大与单点聚焦**：遇到看不清的休止符钩数、符杠层数、隐藏连音数字、临时记号或跳音点，优先打开 `save` 返回的 `macro_views_for_fix`（C 档 `sp≈38px`，含休止符疑点时顶部已拼标准 `1钩/2钩/3钩` 对照卡）；确需补充核对时可调用预算受限的本地放大命令（每小节最多 2 次）：`zoom --run-dir "<RUN_DIR>" <unit_key> <measure> --staff 1|2 [--beat N | --notes A-B | --ref rest|articulation | --corridor top|bottom]`。严禁对同一位置重复放大；看局部放大图时只核对目标位置，不因旁景误改已确认内容。
5. **阶段次数封顶**：`set-meters` 每页 1 次（仅遇 `needs_meter_recheck: true` 修正 1 次）；`review-sheet` 最多 1 次（对标记漏音/拍数异常的窗口开放 1 次定向补救保存额度）；`spanner-apply` 常规 1 轮，**若返回 `needs_spanner_retry: true` 必须按清单补跑第 2 轮**（上限 2 轮，不得跳过），随后进入 `compile`。

---

## 标准 5 步执行流

### 第 1 步 · 准备任务包与 10 秒看图验真

1. 读 1 遍 `<PROJECT_ROOT>\app\step4_omr\prompts\step4_read_skill_precision.md`。
2. 若 `<RUN_DIR>\step4_omr\agent_tasks\manifest.json` 尚未以 `workbuddy` 模式生成，运行：
```powershell
"<PROJECT_ROOT>\runtime\python\python.exe" -X utf8 -m app.agent_step4_cli prepare --profile workbuddy --run-dir "<RUN_DIR>" [--pages "<PAGES>"]
```
   - 若返回 `blocked_by_step3_barline_suspect: true`，先看告警图跑 1 次 `step3-fix`（确认无误再加 `--ignore-barline-suspect`）。
3. 打开 `manifest.json` 的 `vision_probe_window.view_image_path`，报出橙色小节号与前 3 个 `#序号:音高` 红标；看不到像素立刻停机提示开启看图工具。

### 第 2 步 · 跨声部锁定整页拍号与调号（`set-meters`）

1. 读取 `manifest.json` 中的 `meter_candidates`、`key_clef_summary`，依次查看 `meter_strips[]` 的 `meter_strip_path`：
   - **`high`（青色）**：图像无矛盾时直接采纳 CNN 多数票；
   - **`carry`（灰色）**：图上无新拍号时沿用上一小节；
   - **`visual_check`（橙色）**：以实读为准；全页无印刷拍号（`total_votes: 0`）时，结合 `inferred_bar_q` / `suggested_meters_from_duration` 与音值组合法确定拍号，严禁盲填 `4/4`；
   - **`cadenza?`（紫色）**：仅在确认原谱为无小节线自由华彩（或紧接华彩的短收尾）时填 `"unmeasured"`，普通宽小节正常填印刷拍号；
   - **顺手核对调号/谱号**：图上未印调号且标为 `keyless_instrument` 的古典圆号/定音鼓保持 `0`，确有偏差时可在 `_tmp_meters.json` 附带 `"concert_fifths"` / `"key_overrides"` / `"clef_overrides"`。
2. 写入 `<RUN_DIR>\step4_omr\agent_tasks\_tmp_meters.json`（如 `{"1":"4/4","2":"4/4","3":"unmeasured"}`）并运行：
```powershell
"<PROJECT_ROOT>\runtime\python\python.exe" -X utf8 -m app.agent_step4_cli set-meters --run-dir "<RUN_DIR>" "<RUN_DIR>\step4_omr\agent_tasks\_tmp_meters.json"
```
   - 若返回 `needs_meter_recheck: true`，核对告警后修正并重跑 1 次；若返回 `manifest_rebuilt: true`（高密双/三谱表已由本地自动切分为高清精细子窗），**务必重新读取 `manifest.json`** 按新窗口顺序进入第 3 步；进入第 3 步后不再重复调用 `set-meters`。

### 第 3 步 · 逐窗口串行改稿（跳过已有 `out_path`）

按顺序每次处理 1 个未完成窗口：
1. 读 `prompt_path`，打开 `view_image_path` 及该窗附带的 `macro_views`（高密小节按白缝切分的纯黑放大图）。
2. 在可编辑 JSON 骨架上原地审校（**默认增量补漏，不推倒重写本地底稿**）：
   - **常规五线谱 / 大谱表**：
     - 核对左侧蓝框谱号/调号，**完整保留**骨架已预填的中途换谱号 `clef_before`、高置信演奏法 `articulations`、短连音线 `slurs`、本地解码后的临时变音号及自动拆出的共用符头顶层旋律声部 `v1`（核对无误勿删改）；只在亲眼看到本地遗漏或错音时增改 `#`/`b`/`bb`(`flat-flat`)/`×`(`double-sharp`)/`♮`；
     - 数清符杠与附点，超/欠拍优先查连音 `tuplet`（含括号复拍如 `3/8` 中 `(4/8)` 写 `tuplet:{"actual":4,"normal":3}`）或拆双声部（右手用 `v1`/`v2`，左手用 `v5`/`v6`，勿把右手拆到 `v7`）；**小倚音 `"grace": true` 占 0 拍**（不计入总拍长，小节已满拍后末尾多出的小号快速扫音如 `rapide` 跨谱表过门直接标 `grace: true`，勿拆假休止声部或删音）；符干孤立短横写 `tremolo:1`（不缩短主符杠）；
     - 重点**增补**本地小模型容易漏检的符号：长跨度或双层套叠连音线（异音写 `slurs`，相邻同音弧线写 `ties`）、单音 `tr`（`trill:"single"`）与长波浪线 `tr~~~~`（`trill:"start"/"stop"`）、`arpeggiate`、`fermata`、力度与 `wedge`；**`8va`/`8vb`/`15ma`/`15mb` 八度移位虚线统一留到第 4 步 `spanner-apply` 对照 R2 标尺和 `octave_checklist` 精确写入**，第 3 步无标尺单窗勿盲猜端点，更勿把钢琴左手下方的 `2 Ped.`（二踏板）错写成 `15mb`；
     - 双行大谱表跨谱表符杠归入同一 `voice` 用 `staff:1/2` 区分；若骨架未自动拆出双向符干旋律，且同一符头确有上下双向独立符干，再另开 `v1`(`"stem":"up"`) + `v2`(`"stem":"down"`) 共用符头。
   - **吉他/贝斯 5 线+TAB**：锁 S1 红标音位，看清 S2 印刷品格数字后查 `品→弦` 对照表确定弦号（禁默认抄首项）；吉他/贝斯 S2 `pitch` 填比 S1 低八度的实音（`S2=...`）。
   - **5 线架子鼓**：按鼓位速查表逐拍实读每颗鼓件与 16/32 分加花，禁各小节套用固定模板。
3. 将**单行紧凑 JSON** 覆写至 `<RUN_DIR>\step4_omr\agent_tasks\_tmp_win.json` 并保存：
```powershell
"<PROJECT_ROOT>\runtime\python\python.exe" -X utf8 -m app.agent_step4_cli save --run-dir "<RUN_DIR>" --agent workbuddy-deepseek <unit_key> <window_file> "<RUN_DIR>\step4_omr\agent_tasks\_tmp_win.json"
```
4. 按返回指令流转：`stop_retrying: true` 立刻下一窗；`false` 时打开返回的 `macro_views_for_fix`（C 档 `sp≈38px` 高清局部图；首轮精准切疑点拍，若顶部带标准休止符对照卡请直接逐钩比对；二次报错自动退化为带重叠的全小节 C 档分块）与 `specialist_zoom_path` 修正重存，严禁编造图上未印出的 `5:4`/`7:4` 假连音凑拍或把左手整体标到 `staff:1`。

### 第 4 步 · 集中扫尾与 Phase 2 走廊补扫

1. **残余告警扫尾**：运行 `review-sheet`，`flagged_count == 0` 直接跳过；否则看诊断拼图及附带的 `level_c_fix_views`（已自动为漏音/拍数残余窗开放 1 次定向补救保存额度），集中补修 1 次并 `save`。
```powershell
"<PROJECT_ROOT>\runtime\python\python.exe" -X utf8 -m app.agent_step4_cli review-sheet --run-dir "<RUN_DIR>"
```
2. **表情与长连线打包补扫（只加记号，不改音高/时值/拍数）**：
```powershell
"<PROJECT_ROOT>\runtime\python\python.exe" -X utf8 -m app.agent_step4_cli spanner-prepare --run-dir "<RUN_DIR>" [--pages "<PAGES>"]
```
   - 读取 `spanner_manifest.json` 并**依次看完 `plates[]`（大谱表顶部蓝条 `RH#`、底部绿条 `LH#` 标出不遮挡谱面的 0 起始音符序号，直接抄作 `start_idx`/`stop_idx`，杜绝密集长小节数崩）、`corridor_d_sheets[]`（顶部 `8va` 虚线折钩与发夹线 `< >` 方向专检走廊条）与 `micro_zoom_sheets[]`（C 档疑点放大拼板，涵盖同音和弦、密集变音冲突、强弱、演奏法与像素哨兵检出的跳音点）**。超过 2 页时按 `page_batches` 逐页分批阅读并提交 `spanner-apply`（合并写入不覆盖前页）。看 `micro_zoom_sheets[]` 时每格只核对顶部标题指向的目标符号，忽略旁景。
   - **视觉全扫铁律（严禁只抄清单）**：清单与彩色框（琥珀 `D#` 力度 | 青/品红 `W#` 发夹线 | 翠绿 `O#` `8va/8vb` | 蓝 `S#/T#` 连线 | 紫 `X#` 术语）只是局部线索，**必然有漏检也可能误框横杠**；必须用眼睛从上到下、从左到右逐拍扫完整张图，直接照图补齐原始引擎常漏检的全部非音符表达层：
     - **连音线（`slurs` / `ties` / `cross_bar_slurs`）**：上方长乐句大弧线、内部短连线、下谱表下方弧线、同音延音线；
     - **演奏法与装饰音（`articulations` / `ornaments`）**：跳音点 `staccato`、重音 `accent`、保持音横线 `tenuto`、顿音 `staccatissimo`、琶音 `arpeggiate`、延长号 `fermata`、颤音 `trill-mark`；
     - **强弱、发夹线与微小变音修正（`dynamics` / `wedges` / `accidental_fixes`）**：同一拍不重复写 `p`+`mp`（若第 3 步误把 `mp` 写成 `mf`，可在 `dynamics` 传正确值原位覆盖）；发夹线带 `"placement":"above"/"below"` 与 `staff`（写反方向可直接传正确 `type` 覆盖）；单音重音 `>` 写 `articulations:"accent"`，严禁写成起止同音的零长度 `wedge`，误框在横杠上的 `W#` 直接忽略；在 `micro_zoom_sheets[]` 3 倍放大图上亲眼看清同音和弦或半音阶同音对带 `♮`/`#` 时，直接通过 `accidental_fixes` 修正（不必因怕动底稿而留着错升号）；
     - **术语、速度、八度线与踏板（`words` / `octave_shifts` / `pedals`）**：全部速度词、表情术语（如 `crescendo e accel.`、`très rapide`）、`8va`（`shift_type:"down"`）/`8vb`（`"up"`）与 `Ped.`。**`octave_checklist` 列出的全部八度虚线必须逐条核对 R2 `RH#`/`LH#` 标尺并写入 `octave_shifts`**（若第 3 步曾误写粗略端点，此处提交会自动替换旧端点，严禁以「窗口里已写过」为由跳过）。
   - 补丁顶层字段使用 `wedges` / `slurs` / `ties` / `cross_bar_slurs` / `octave_shifts` / `pedals` / `dynamics` / `words` / `ornaments` / `articulations` / `accidental_fixes`（端点统一 `start_m`、`start_voice`、`start_idx`、`stop_m`、`stop_voice`、`stop_idx`），写入 `<RUN_DIR>\step4_omr\agent_tasks\_tmp_spanner_patch.json` 并应用：
```powershell
"<PROJECT_ROOT>\runtime\python\python.exe" -X utf8 -m app.agent_step4_cli spanner-apply --run-dir "<RUN_DIR>" "<RUN_DIR>\step4_omr\agent_tasks\_tmp_spanner_patch.json"
```
   - 若返回 `needs_spanner_retry: true`，**必须**按 `octave_endpoint_mismatches` / `unverified_*_units` / `dense_bars_missing_slurs` 补看对应图并补跑第 2 轮 `spanner-apply`（上限 2 轮，不得跳过，否则 `compile` 会拦截），随后进入第 5 步。

### 第 5 步 · 核对完成度并编译导出

```powershell
"<PROJECT_ROOT>\runtime\python\python.exe" -X utf8 -m app.agent_step4_cli status --run-dir "<RUN_DIR>"
"<PROJECT_ROOT>\runtime\python\python.exe" -X utf8 -m app.agent_step4_cli compile --run-dir "<RUN_DIR>" --agent workbuddy-deepseek [--pages "<PAGES>"]
```
汇报：锁定拍号表、总窗口数、自动跳过休止窗数、节拍匹配率、DTD 校验结果与导出 `.musicxml` 路径。
