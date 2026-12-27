<div align="center">

<img src="app/static/notelens-icon.svg" alt="NoteLens Icon" width="76" height="76" />

# NoteLens

**Open-source desktop OMR workbench that turns sheet music PDFs & images — up to 64-page 21-staff orchestral full scores — into editable, playable MusicXML 4.0 & Standard MIDI (`.mid`).**

[English](README.md) · [简体中文](README_ZH.md) · [日本語](README_JA.md)

[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-09655d.svg)](LICENSE)
[![Release v1.1.2](https://img.shields.io/badge/Release-v1.1.2_Portable-0d9488.svg)](https://github.com/2033672081-glitch/NoteLens/releases)
[![Output: MusicXML 4.0 & MIDI](https://img.shields.io/badge/Output-MusicXML_4.0_%26_MIDI-16191B.svg)](docs/examples/)
[![UI Languages: 10](https://img.shields.io/badge/UI_Languages-10-5E5953.svg)](#internationalization)

</div>

> **v1.1.2 · Desktop Agent**
>
> Desktop Agent now checks bar boundaries, time signatures and notation window by window. Severe timing or layout issues block automatic delivery. Extract the full folder, launch NoteLens.exe on Windows or NoteLens.app on Apple Silicon, then generate new instructions. [Upgrade guide](docs/agent-review.md)
>
> [Windows x64](https://github.com/2033672081-glitch/NoteLens/releases/download/v1.1.2/NoteLens-v1.1.2-win64-portable.zip) · [Mac (Apple Silicon)](https://github.com/2033672081-glitch/NoteLens/releases/download/v1.1.2/NoteLens-v1.1.2-macos-arm64-portable.zip)

<p align="center">
  <img src="docs/assets/showcase_00_sibelius_64p_en.jpg" alt="NoteLens Sibelius Symphony No. 5 64-page Full Orchestral Score to MusicXML 4.0" width="100%" />
</p>

## Why NoteLens

Standard optical music recognition tools often scramble notes on dense orchestral scores, multi-voice solo violin, skewed vintage scans, or rock band TAB books — and routinely drop slurs, dynamics, articulations, lyrics, and foreign expression terms.

NoteLens combines a **local deterministic geometry engine** with **strong multimodal vision models** (via your own VLM API or desktop AI Agents):
- **Review musical markings** — Check slurs, dynamics, hairpins, articulations, lyrics and expression text against the original score.
- **5-Language Term Auto-Normalization**: Automatically converts Italian, German, French, English, and Russian expression & technique markings into standard universal notation terms recognized by MuseScore, Sibelius, Dorico, Cubase, and FL Studio.
- **Deterministic Structure & Multi-Format Export**: Local code handles pixel-accurate staff tracking, transposing part detection, 3× barline corridor slicing, beat-conservation verification, and MusicXML 4.0 DTD checks — with built-in one-click export to **MusicXML 4.0**, **MIDI (`.mid`)**, part packs, and offline **`.wav`** audio.

---

## Representative Showcase Examples

The 8 scores below match our showcase video, all transcribed with NoteLens connected to **Gemini 4 Neon** (including the **complete 64-page 1st movement** of Sibelius Symphony No. 5 and the **complete 13-page full piece** of Ravel's *Jeux d'eau*). All generated `.musicxml` files are included in [`docs/examples/`](docs/examples/) for direct inspection in MuseScore, Dorico, Sibelius, Cubase, or FL Studio.

| # | Category | Representative Score | Key Highlights | Verified Output | Sample |
|---:|---|---|---|---|---|
| 1 | **Full-Movement Orchestral Score** | **Jean Sibelius** — *Symphony No. 5, Mvt. 1* (**Full 64 pages**) | 21 transposing orchestral parts, 12/8↔3/4 meter shifts, mid-movement 21-staff `ff` key change, continuous 16:53 full movement | **536 / 536** bars · **21,050** notes · **9.92 MB** single file | [`.musicxml`](docs/examples/00_sibelius_symphony5_mvt1_64p.musicxml) |
| 2 | **Dense Modernist Orchestral** | **Stravinsky** — *The Rite of Spring* (1921, p.1–3) | 22 transposing parts, bassoon tenor clef, 16 intersecting woodwind/string staves, French terms auto-normalized | **858 / 858** part-bars · **0** DTD errors | [`.musicxml`](docs/examples/01_stravinsky_rite_of_spring_1921_p1-3.musicxml) |
| 3 | **3-Staff Pipe Organ** | **J.S. Bach** — *Toccata & Fugue, BWV 565* (p.1–2) | Independent manuals + pedal staff, mordents, fermatas, mid-staff clef switches | **44 / 44** part-bars · **811** notes · **0** DTD errors | [`.musicxml`](docs/examples/03_bach_toccata_fugue_bwv565_p1-2.musicxml) |
| 4 | **Solo Violin Polyphony** | **H.W. Ernst** — *The Last Rose of Summer* (p.2–3) | Single-staff dual voices, left-hand pizzicato (`+`), harmonics & triple stops | **44** bars · **662** notes · **131** slurs | [`.musicxml`](docs/examples/04_ernst_last_rose_of_summer_p2-3.musicxml) |
| 5 | **SATB Choir + Lyrics** | **W.A. Mozart** — *Requiem: Dies Irae, K. 626* (p.13–14) | 4-part choir + piano reduction, syllabic Latin lyrics with cross-line hyphens | **95 / 95** part-bars · **860** notes · **5** parts | [`.musicxml`](docs/examples/05_mozart_requiem_dies_irae_k626_p13-14.musicxml) |
| 6 | **Deskewed Vintage Scan** | **P. de Sarasate** — *Zigeunerweisen, Op. 20* (p.1–2) | Skewed vintage scan deskewed via CamScanner, solo violin cadenza + piano | **64 / 64** part-bars · **886** notes · **81** slurs | [`.musicxml`](docs/examples/06_sarasate_zigeunerweisen_op20_p1-2.musicxml) |
| 7 | **Progressive Rock Band TAB** | **King Crimson** — *21st Century Schizoid Man* (p.1–3) | Strips Japanese prose, 3-verse lyrics, Alto Sax, 6-line Guitar TAB, dual Bass TAB & Drums | **6** tracks · **9** staves · **995** notes | [`.musicxml`](docs/examples/07_king_crimson_21st_century_schizoid_man_p1-3.musicxml) |
| 8 | **Dense Solo Piano (Full Piece)** | **Maurice Ravel** — *Jeux d'eau* (**Complete 13 pages**) | E major rapid 32nd/64th-note arpeggios, 4/4↔2/4 meter shifts, 8va, frequent clef changes & French markings | **88 / 88** bars · **4,313** notes · **472** slurs | [`.musicxml`](docs/examples/08_ravel_jeux_deau_full.musicxml) |

> Note: The CamScanner scan-cleanup demo example (*Chopin Ballade No. 1*, p.1–2) is also preserved in [`docs/examples/02_chopin_ballade_no1_1836_p1-2.musicxml`](docs/examples/02_chopin_ballade_no1_1836_p1-2.musicxml).

<details open>
<summary><b>Click to expand / collapse all Before &amp; After comparison plates</b></summary>

#### 01 · Full-Movement Orchestral Score (64 Pages) — Jean Sibelius, *Symphony No. 5, Mvt. 1*
<img src="docs/assets/showcase_00_sibelius_64p_en.jpg" alt="Sibelius Symphony No. 5 64-page comparison" width="100%" />

#### 02 · Dense Modernist Orchestral — Stravinsky, *The Rite of Spring* (1921)
<img src="docs/assets/showcase_01_rite.jpg" alt="Stravinsky Rite of Spring 1921 comparison" width="100%" />

#### 03 · 3-Staff Pipe Organ — J.S. Bach, *Toccata & Fugue in D minor, BWV 565*
<img src="docs/assets/showcase_03_bach.jpg" alt="Bach BWV 565 organ comparison" width="100%" />

#### 04 · Solo Violin Polyphony — H.W. Ernst, *The Last Rose of Summer*
<img src="docs/assets/showcase_04_ernst.jpg" alt="Ernst Last Rose solo violin comparison" width="100%" />

#### 05 · SATB Choir + Latin Lyrics — W.A. Mozart, *Requiem: Dies Irae, K. 626*
<img src="docs/assets/showcase_05_mozart.jpg" alt="Mozart Requiem Dies Irae comparison" width="100%" />

#### 06 · Deskewed Vintage Scan — P. de Sarasate, *Zigeunerweisen, Op. 20*
<img src="docs/assets/showcase_06_sarasate_en.jpg" alt="Sarasate Zigeunerweisen comparison" width="100%" />

#### 07 · Progressive Rock Band TAB — King Crimson, *21st Century Schizoid Man*
<img src="docs/assets/showcase_07_king_crimson.jpg" alt="King Crimson 21st Century Schizoid Man comparison" width="100%" />

#### 08 · Dense Solo Piano (Complete 13 Pages) — Maurice Ravel, *Jeux d'eau*
<img src="docs/assets/showcase_08_ravel.jpg" alt="Ravel Jeux d'eau comparison" width="100%" />

</details>

---

## Desktop Workbench & Workflow

<p align="center">
  <img src="docs/assets/ui-home.png" alt="NoteLens Glacier Glass Desktop Workbench Home" width="100%" />
</p>

1. **External Scan & Photo Cleanup (Optional)** — Built-in CamScanner integration removes yellowing, bleed-through, perspective skew, and margin rulers from old scans or phone photos before recognition.
2. **Local Geometry Tracking & 3× Slicing** — Deterministic computer vision maps every staff, transposing key (`A`, `Bb`, `D`, `F`), and barline across pages, cutting magnified local slices for multimodal reading.
3. **Flexible Model Connection (VLM API & Parallel Agents)** — Connect any OpenAI-compatible, Gemini, Claude, or self-hosted multimodal API in Settings for one-click runs, or delegate local page slices to desktop AI Agents. When processing multi-page books, you can launch **multiple Agents in parallel across pages** according to your quota to multiply speed several-fold.
4. **Beat Conservation, 5-Language Term Normalization & DTD Validation** — Every measure is verified for beat conservation, voice alignment, slur closure, IT/DE/FR/EN/RU term standardization, and strict MusicXML 4.0 DTD compliance.

### Side-by-Side Proofreading, Optical Erase & One-Click MIDI Export (New in v1.0.2)

<p align="center">
  <img src="docs/assets/ui-preview-midi.jpg" alt="NoteLens Score Preview, Offline Playback, and One-Click MusicXML / MIDI Export" width="100%" />
</p>

- **Three Live Views**: switch between continuous **Score View**, **Side-by-Side Original Scan Compare**, and **Optical Erase Overlay** to inspect every measure against the original print.
- **Built-in Playback & Export**: click anywhere on the engraved score for offline multi-track playback (`WebMscore` + `MuseScore_General_HQ.sf3`), circle regions for AI spot polish, or one-click export full score **`.musicxml`**, Standard **MIDI (`.mid`)**, individual part ZIPs, and **`.wav`** audio.

---

## Model Transparency & Measured Speed

- **Model used for showcase examples**: All showcase scores above were transcribed with **Gemini 4 Neon**.
- **Software cost**: NoteLens is open-source and free (`AGPL-3.0`); you only use your own model quota or API key.
- **Measured single-page serial speed**:
  - Solo, chamber, vocal, and organ scores: **~7–11 minutes / page** (2-page complete run ~14–23 minutes).
  - Dense 22-part orchestral full scores (*The Rite of Spring*, 67 slice units): **~14 minutes / page** (3-page complete run ~43 minutes).
- **Multi-Agent parallel speedup**: For full multi-page scores (such as 64-page symphonies or 13-page solo works), launch multiple Agents concurrently on different pages based on your quota to accelerate total turnaround by several times.
- **Model selection advice**: Reading accuracy on dense multi-voice scores varies considerably across vision models. Choose models with strong multimodal visual precision (such as Gemini / Claude / GPT) for best results.
- **Weak-model mode status (Beta / WIP)**: The weak-model / lightweight desktop Agent profile (`--profile workbuddy`, e.g., DeepSeek / Qwen / Hunyuan) is still under active adaptation and not yet finalized; expect occasional edge cases on very dense scores until adaptation completes.

---

## Quick Start

Runs on **CPU-only** computers (no NVIDIA GPU needed).

### One-Click AI Agent Install Prompt (Cursor / Claude Code / Codex / Trae / Antigravity / OpenClaw)

```text
Please install and launch the open-source desktop app NoteLens (https://github.com/2033672081-glitch/NoteLens):
1. On Windows: download the latest win64-portable.zip from https://github.com/2033672081-glitch/NoteLens/releases, extract it to a local folder (includes bundled Python, Copista weights, and offline SoundFont), create a desktop shortcut, and launch NoteLens.exe.
2. On Apple Silicon, extract the macOS arm64 portable ZIP and open NoteLens.app inside the intact NoteLens folder. For Intel Macs, Linux or if a download fails, follow the source setup in README.md.
3. Tell me the installation path and how to launch it next time once running.
```

### Windows Portable Build (Recommended — Ready to Run)

Download **`NoteLens-v1.1.2-win64-portable.zip`** from [GitHub Releases](https://github.com/2033672081-glitch/NoteLens/releases), extract to any folder, and double-click **`NoteLens.exe`** to open the standalone desktop window.

The Windows portable build includes an embedded Python 3.12 runtime, `Copista` local anchor weights, `BACHI` neural harmony weights, and the `MuseScore_General_HQ.sf3` offline SoundFont — no Python installation needed.

### macOS / Linux (From Source, Python 3.11+)

```bash
git clone https://github.com/2033672081-glitch/NoteLens.git
cd NoteLens
chmod +x start.sh
./start.sh
```

### Windows (From Source, Python 3.11+)

```powershell
git clone https://github.com/2033672081-glitch/NoteLens.git
cd NoteLens
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
$env:PYTHONUTF8 = "1"
$env:PYTHONPATH = "$PWD;$PWD\vendor\copisteria\src"
.\.venv\Scripts\python -X utf8 -m uvicorn app.server:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in your browser.

### Optional Configuration

- **Local anchor weights** (`Copista-28m` / `Copista-2m`): already bundled in the portable releases; when running from source, download in the Settings drawer (supports custom mirrors such as `https://hf-mirror.com`).
- **Offline HQ SoundFont**: already bundled in the portable releases; for source runs, see [`app/static/soundfonts/README.md`](app/static/soundfonts/README.md).
- **Custom output directory**: defaults to `./outputs/`. Override via environment variables or a gitignored `.env.local` file (`NOTELENS_OUT_DIR`, `NOTELENS_ROSTER_OUT_ROOT`, `NOTELENS_HD_EXPORT_DIR`).

---

## Internationalization

UI labels and rendered Step 2 / Step 3 diagnostic overlays support **10 languages**:

`English` · `简体中文` · `繁體中文` · `日本語` · `한국어` · `Français` · `Español` · `Русский` · `Italiano` · `العربية (RTL with LTR score isolation)`

Exported MusicXML `<part-name>` fields always keep canonical English or original engraved instrument names so DAW / engraving sound maps remain intact.

---

## Running Tests

```bash
PYTHONPATH=".:vendor/copisteria/src" python -m unittest discover -s tests -p "test_*.py"
```

---

## License & Acknowledgments

- Licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)**. See [`LICENSE`](LICENSE).
- Built with [Copisteria / Copista](https://github.com/diego-m-m/copisteria) (Apache-2.0), [WebMscore](https://github.com/LibreScore/webmscore) (GPL-3.0), [RapidOCR](https://github.com/RapidAI/RapidOCR), and [FastAPI](https://fastapi.tiangolo.com/).
