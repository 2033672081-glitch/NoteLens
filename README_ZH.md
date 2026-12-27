<div align="center">

<img src="app/static/notelens-icon.svg" alt="NoteLens 图标" width="76" height="76" />

# NoteLens

**开源免费的桌面光学识谱工作台：将五线谱 PDF 与乐谱图片转录为可编辑、可试听的标准 MusicXML 4.0，并支持一键导出 MIDI（`.mid`）。**

[English](README.md) · [简体中文](README_ZH.md) · [日本語](README_JA.md)

[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-09655d.svg)](LICENSE)
[![Release v1.1.2](https://img.shields.io/badge/Release-v1.1.2_便携版-0d9488.svg)](https://github.com/2033672081-glitch/NoteLens/releases)
[![Output: MusicXML 4.0 & MIDI](https://img.shields.io/badge/Output-MusicXML_4.0_%26_MIDI-16191B.svg)](docs/examples/)
[![界面语言: 10种](https://img.shields.io/badge/UI_Languages-10-5E5953.svg)](#多语言支持)

</div>

> **v1.1.2 · 桌面 Agent 识谱更新**
>
> 新增小节线、拍号和逐窗记号复核，严重节拍或结构异常会阻止自动推送。请完整解压，Windows 双击 NoteLens.exe，苹果芯片 Mac 双击同目录的 NoteLens.app。升级后请重新生成 Agent 口令。[升级说明](docs/agent-review.md)
>
> [Windows x64](https://github.com/2033672081-glitch/NoteLens/releases/download/v1.1.2/NoteLens-v1.1.2-win64-portable.zip) · [Mac (Apple Silicon)](https://github.com/2033672081-glitch/NoteLens/releases/download/v1.1.2/NoteLens-v1.1.2-macos-arm64-portable.zip)

<p align="center">
  <img src="docs/assets/showcase_00_sibelius_64p.jpg" alt="NoteLens 西贝柳斯第五交响曲 64 页整乐章原谱与 MusicXML 4.0 指挥总谱对照" width="100%" />
</p>

## 项目定位

面对高密度多声部管弦乐总谱、无伴奏小提琴复调、歪斜泛黄老扫描件，以及夹杂外语说明与鼓组的乐队总谱，传统识谱软件常把音符识乱，连音线、强弱与演奏法也会大量丢失。

NoteLens 结合**本地确定性几何引擎**与**外部多模态视觉大模型**：
- **核对音乐记号**　对照原谱检查连线、力度、发夹、演奏法、歌词和表情文字。
- **多语种术语自动标准化**：自动将原谱中的意 / 德 / 法 / 英 / 俄五语表情与演奏标记转为 MuseScore、Sibelius、Dorico、Cubase 等软件通用的标准音乐术语。
- **全流程精确校验与多格式导出**：本地程序负责逐行定轨、移调参数识别、沿小节线切出 3 倍清晰切片，并在输出前校验拍值守恒与 MusicXML 4.0 DTD 规范；工作台支持一键导出标准 **MusicXML 4.0 总谱**、**MIDI（`.mid`）**、分谱包与 `.wav` 音频。

---

## 实测样例展示（与宣发视频一致）

以下 8 套乐谱均为接入多模态视觉模型（**Gemini 4 Neon**）跑完全流程的真实样例（其中《西贝柳斯第五交响曲》为 **64 页整乐章**，《水之嬉戏》为 **13 页整首全曲**）。对应的 MusicXML 4.0 成品文件全部放在 [`docs/examples/`](docs/examples/)，可直接拖入 MuseScore、Dorico、Sibelius、Cubase 或 FL Studio 查验。

| # | 乐谱类型 | 代表样例 | 谱面难点与还原细节 | 校验结果 | 样例文件 |
|---:|---|---|---|---|---|
| 1 | **长篇交响总谱（开场全卷）** | **西贝柳斯**《第五交响曲》第一乐章（**全卷 64 页**） | 21 声部多乐器移调、12/8 与 3/4 变拍、中段 21 声部全奏换调、16 分 53 秒整乐章连续转译 | **536 / 536** 小节 · **21,050** 音符 · 单文件 **9.92 MB** | [`.musicxml`](docs/examples/00_sibelius_symphony5_mvt1_64p.musicxml) |
| 2 | **大编制管弦乐总谱** | **斯特拉文斯基**《春之祭》引子（1921，第 1–3 页） | 22 声部移调总谱、巴松次中音谱号变拍、排练号 5 起 16 行木管与弦乐拨奏交叉、法语术语标准化 | **858 / 858** 声部小节精确 · **0** DTD 异常 | [`.musicxml`](docs/examples/01_stravinsky_rite_of_spring_1921_p1-3.musicxml) |
| 3 | **三行管风琴大谱表** | **巴赫**《d 小调托卡塔与赋格 BWV 565》（第 1–2 页） | 手键盘双行加独立脚键盘分轨，保留波音、延长记号与中段换谱号 | **44 / 44** 声部小节精确 · **811** 音符 · **0** DTD 异常 | [`.musicxml`](docs/examples/03_bach_toccata_fugue_bwv565_p1-2.musicxml) |
| 4 | **无伴奏小提琴复调** | **恩斯特**《夏日最后的玫瑰》练习曲 No. 6（第 2–3 页） | 单行谱表双声部分层，还原左手拨弦（`+`）、泛音与双三音和弦 | **44** 小节 · **662** 音符 · **131** 组连线 | [`.musicxml`](docs/examples/04_ernst_last_rose_of_summer_p2-3.musicxml) |
| 5 | **SATB 四声部合唱** | **莫扎特**《安魂曲 K. 626 · 末日经》（第 13–14 页） | 女高/女低/男高/男低四声部加钢琴缩谱，拉丁文歌词跨行连字符绑定音符 | **95 / 95** 声部小节精确 · **860** 音符 · **5** 声部 | [`.musicxml`](docs/examples/05_mozart_requiem_dies_irae_k626_p13-14.musicxml) |
| 6 | **歪斜老扫纠偏实测** | **萨拉萨蒂**《流浪者之歌 Op. 20》（第 1–2 页） | 歪斜老扫描件经扫描全能王纠偏，上方独奏小提琴高把位华彩与下方钢琴同步 | **64 / 64** 声部小节精确 · **886** 音符 · **81** 组连线 | [`.musicxml`](docs/examples/06_sarasate_zigeunerweisen_op20_p1-2.musicxml) |
| 7 | **前卫摇滚多轨总谱** | **深红之王**《21st Century Schizoid Man》（第 1–3 页） | 自动剔除日文说明文字，三段英文歌词、萨克斯、吉他 6 线 TAB、双贝斯 TAB 与六连音鼓组 | **6** 轨 **9** 行 · **995** 音符 | [`.musicxml`](docs/examples/07_king_crimson_21st_century_schizoid_man_p1-3.musicxml) |
| 8 | **高难度钢琴独奏（整首全曲）** | **拉威尔**《水之嬉戏》（**全曲 13 页**） | E 大调密集三十二/六十四分水波琶音、4/4 与 2/4 变拍、8va、频繁换谱号与法语表情记号 | **88 / 88** 小节 · **4,313** 音符 · **472** 组连线 | [`.musicxml`](docs/examples/08_ravel_jeux_deau_full.musicxml) |

> 注：视频中扫描全能王高清化演示所用的《肖邦第一叙事曲》老扫描件对比成品同样保留在 [`docs/examples/02_chopin_ballade_no1_1836_p1-2.musicxml`](docs/examples/02_chopin_ballade_no1_1836_p1-2.musicxml)。

<details open>
<summary><b>点击展开或收起全部高清原谱与成品对照图</b></summary>

#### 01 · 长篇交响总谱（64 页整乐章）— 西贝柳斯《第五交响曲》第一乐章
<img src="docs/assets/showcase_00_sibelius_64p.jpg" alt="西贝柳斯第五交响曲 64 页原谱与成品对照" width="100%" />

#### 02 · 大编制管弦乐总谱 — 斯特拉文斯基《春之祭》（1921）
<img src="docs/assets/showcase_01_rite.jpg" alt="斯特拉文斯基春之祭原谱与成品对照" width="100%" />

#### 03 · 三行管风琴大谱表 — 巴赫《d 小调托卡塔与赋格 BWV 565》
<img src="docs/assets/showcase_03_bach.jpg" alt="巴赫 BWV 565 管风琴三行谱对照" width="100%" />

#### 04 · 无伴奏小提琴复调 — 恩斯特《夏日最后的玫瑰》
<img src="docs/assets/showcase_04_ernst.jpg" alt="恩斯特夏日最后的玫瑰对照" width="100%" />

#### 05 · SATB 四声部合唱 — 莫扎特《安魂曲 K. 626 · 末日经》
<img src="docs/assets/showcase_05_mozart.jpg" alt="莫扎特安魂曲末日经四声部合唱对照" width="100%" />

#### 06 · 歪斜老扫纠偏实测 — 萨拉萨蒂《流浪者之歌 Op. 20》
<img src="docs/assets/showcase_06_sarasate.jpg" alt="萨拉萨蒂流浪者之歌对照" width="100%" />

#### 07 · 前卫摇滚多轨总谱 — 深红之王《21st Century Schizoid Man》
<img src="docs/assets/showcase_07_king_crimson.jpg" alt="深红之王前卫摇滚多轨 TAB 对照" width="100%" />

#### 08 · 高难度钢琴独奏（全曲 13 页）— 拉威尔《水之嬉戏》
<img src="docs/assets/showcase_08_ravel.jpg" alt="拉威尔水之嬉戏钢琴独奏对照" width="100%" />

</details>

---

## 桌面工作台与处理流程

<p align="center">
  <img src="docs/assets/ui-home.png" alt="NoteLens 桌面工作台主界面" width="100%" />
</p>

1. **老扫描件与拍照图片高清化预处理（可选）**：工作台内置外部应用「扫描全能王」预处理入口，可先把泛黄、透墨、歪斜或带金属刻度尺的老扫描件和手机拍照图片清洗为清晰黑白谱面，再自动回传识谱。
2. **本地确定性几何引擎定轨切框**：按像素坐标识别每行五线谱、移调参数（A、降B、D、F 等）与小节线位置，切出 3 倍局部清晰切片交给视觉模型精读。
3. **支持自有 API 与多 Agent 并行提速**：可在设置中填入自己的多模态视觉模型 API Key（兼容 OpenAI、Gemini、Claude 及自部署接口）一键跑通，也可以交由外部桌面智能体接管切片。处理整本多页长谱时，可以同时拉起多个 Agent 并行处理不同页面，按自己的额度灵活分配，整体提速数倍。
4. **拍值守恒校验与五语术语标准化**：逐小节检查拍值守恒、跨行连线闭合、意/德/法/英/俄五语术语标准化以及 MusicXML 4.0 DTD 合法性。

### 双页对照、光学擦除、离线试听与一键导出 MIDI（v1.0.2 新增）

<p align="center">
  <img src="docs/assets/ui-preview-midi.jpg" alt="NoteLens 实时看谱、试听与一键导出 MusicXML 4.0 / MIDI 界面" width="100%" />
</p>

- **三种实时核验视图**：支持切换「纯看谱」「双页并排」「光学擦除」模式，拉动擦除线就能逐小节与原版扫描件叠合比对。
- **内置离线试听与一键导出**：基于本地 WebMscore 与离线音色库 `MuseScore_General_HQ.sf3`，点击谱面任意位置即可多轨同步发声；支持圈选疑难小节局部 AI 精修，以及一键导出标准 **MusicXML 4.0 总谱**、**MIDI（`.mid`）**、分谱包与 `.wav` 音频。

---

## 实测模型、耗时与选型建议

- **本次展示所用模型**：以上展示样例均由 **Gemini 4 Neon** 协同完成。
- **费用说明**：NoteLens 软件本体开源免费（AGPL-3.0），使用过程仅消耗你自己配置的模型额度或 API。
- **单页串行实测耗时参考**：
  - 常规独奏、室内乐、合唱与管风琴谱：单页约 **7–11 分钟**（双页完整流程约 14–23 分钟）。
  - 大型 22 声部管弦乐总谱（《春之祭》，共 67 个独立切片单元）：单页约 **14 分钟**（三页完整流程约 43 分钟）。
- **多 Agent 并行加速**：实际跑多页长谱时，可同时拉起多个桌面 Agent 并发处理不同页面，按自有额度自由分配，总耗时可缩短数倍。
- **模型选择建议**：不同模型对高密度复杂乐谱的识别精度差距明显，建议优先选择多模态视觉能力强的模型（如 Gemini / Claude / GPT）。
- **弱模型适配进度说明（Beta / 适配中）**：面向国产/轻量桌面 Agent 的「弱模型高精度」模式（`--profile workbuddy`，如 DeepSeek / 千问 / 混元等）目前仍在持续适配调优中，尚未全部完成，处理高密复杂谱面时仍可能出现个别误差或不稳定情况，正式稳定请先使用强模型模式。

---

## 快速启动

纯 CPU 电脑即可运行，不需要独立显卡。

### AI Agent 一键安装口令（推荐，直接发给 Cursor / Claude Code / Codex / Trae / Antigravity / OpenClaw 等）

```text
请帮我在本地安装并启动开源桌面软件 NoteLens（仓库：https://github.com/2033672081-glitch/NoteLens ）：
1. 如果我是 Windows：优先去 https://github.com/2033672081-glitch/NoteLens/releases 下载最新的 win64-portable.zip 便携包，解压到本地文件夹（已内置 Python、本地模型权重和离线音色库），顺手在桌面建个快捷方式，然后直接运行 NoteLens.exe 打开软件窗口。
2. 苹果芯片 Mac 请下载 macOS arm64 便携包并完整解压，在 NoteLens 文件夹内打开 NoteLens.app。Intel Mac、Linux 或便携包下载受阻时，按 README_ZH.md 从源码启动。
3. 确认软件成功启动后，告诉我安装位置和下次怎么打开。
```

### Windows 免安装便携版（推荐，下载即用）

前往 [GitHub Releases](https://github.com/2033672081-glitch/NoteLens/releases) 下载 **`NoteLens-v1.1.2-win64-portable.zip`**，解压到任意目录后双击 **`NoteLens.exe`** 即可打开独立桌面窗口。

便携包已内置独立 Python 3.12 运行环境、`Copista` 本地锚点权重、`BACHI` 神经和声权重与 `MuseScore_General_HQ.sf3` 离线高质量音色库，无需手动安装 Python。

### macOS / Linux（源码运行，推荐 Python 3.11+）

```bash
git clone https://github.com/2033672081-glitch/NoteLens.git
cd NoteLens
chmod +x start.sh
./start.sh
```

### Windows（源码运行，推荐 Python 3.11+）

```powershell
git clone https://github.com/2033672081-glitch/NoteLens.git
cd NoteLens
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
$env:PYTHONUTF8 = "1"
$env:PYTHONPATH = "$PWD;$PWD\vendor\copisteria\src"
.\.venv\Scripts\python -X utf8 -m uvicorn app.server:app --host 127.0.0.1 --port 8000
```

启动后在浏览器打开 **http://127.0.0.1:8000**。

### 可选资源与目录配置

- **本地锚点权重**：便携版已内置；源码运行时可在设置抽屉一键下载（支持填写国内镜像，例如 `https://hf-mirror.com`）。
- **离线高质量音色库**：便携版已内置；源码运行放置方式见 [`app/static/soundfonts/README.md`](app/static/soundfonts/README.md)。
- **自定义输出目录**：默认保存在 `./outputs/`，可通过环境变量或 `.env.local` 配置 `NOTELENS_OUT_DIR`、`NOTELENS_ROSTER_OUT_ROOT`、`NOTELENS_HD_EXPORT_DIR`。

---

## 多语言支持

全部界面文案以及第 2、3 步图片上的标注均已适配 **10 种语言**：

`English` · `简体中文` · `繁體中文` · `日本語` · `한국어` · `Français` · `Español` · `Русский` · `Italiano` · `العربية（RTL 排版与乐谱区 LTR 隔离）`

无论切换哪种界面语言，导出的 MusicXML `<part-name>` 都会保持标准英文或原谱名称，不破坏制谱软件的自动音色映射。

---

## 运行单元测试

```bash
PYTHONPATH=".:vendor/copisteria/src" python -m unittest discover -s tests -p "test_*.py"
```

---

## 开源协议与致谢

- 采用 **GNU Affero General Public License v3.0（AGPL-3.0）** 开源，详见 [`LICENSE`](LICENSE)。
- 底层能力基于 [Copisteria / Copista](https://github.com/diego-m-m/copisteria)（Apache-2.0）、[WebMscore](https://github.com/LibreScore/webmscore)（GPL-3.0）、[RapidOCR](https://github.com/RapidAI/RapidOCR) 与 [FastAPI](https://fastapi.tiangolo.com/)。
