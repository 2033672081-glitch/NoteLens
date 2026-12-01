<div align="center">

<img src="app/static/notelens-icon.svg" alt="NoteLens Icon" width="76" height="76" />

# NoteLens

**Open-source desktop OMR workbench that turns complex orchestral, antique, organ, choral, and rock band TAB scores into clean, editable, playable MusicXML 4.0.**

[English](README.md) · [简体中文](README_ZH.md) · [日本語](README_JA.md)

[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-09655d.svg)](LICENSE)
[![Release v1.0.0](https://img.shields.io/badge/Release-v1.0.0_Portable-0d9488.svg)](https://github.com/2033672081-glitch/NoteLens/releases)
[![MusicXML 4.0](https://img.shields.io/badge/Output-MusicXML_4.0-16191B.svg)](docs/examples/)
[![UI Languages: 10](https://img.shields.io/badge/UI_Languages-10-5E5953.svg)](#internationalization)

</div>

<p align="center">
  <img src="docs/assets/hero-showcase.png" alt="NoteLens Archive Plate Reveal: Stravinsky The Rite of Spring 1921 Scan to MusicXML 4.0" width="100%" />
</p>

## Why NoteLens

Standard optical music recognition tools often break down on dense orchestral scores, multi-voice solo violin, yellowed 19th-century prints, or Japanese rock band TAB books with mixed prose and drum kits.

NoteLens combines a **local deterministic geometry engine** (pixel-accurate staff tracking, transposing part detection, barline corridor slicing, beat-conservation checks, and MusicXML 4.0 DTD validation) with **strong multimodal vision models** (via your own VLM API or desktop AI Agents). Local code handles structure and verification; the vision model focuses purely on reading magnified 3× score slices.

---

## Representative Showcase Examples

The 8 scores below are representative examples featured in our showcase video, all transcribed with NoteLens connected to a strong multimodal model (**Gemini 4 Neon**) and rendered directly from the output `.musicxml` via local WebMscore. All 8 generated `.musicxml` files are included in [`docs/examples/`](docs/examples/) for inspection in MuseScore, Dorico, Sibelius, or Finale.

| # | Category | Representative Score | Key Highlights | Verified Output | Sample |
|---:|---|---|---|---|---|
| 1 | **Orchestral Full Score** | **Stravinsky** — *The Rite of Spring* (1921, p.1–3) | 22 transposing parts, bassoon tenor clef, 16 intersecting woodwind/string staves | **858 / 858** part-bars · **0** DTD errors | [`.musicxml`](docs/examples/01_stravinsky_rite_of_spring_1921_p1-3.musicxml) |
| 2 | **Antique First Edition (HD)** | **Chopin** — *Ballade No. 1, Op. 23* (1836, p.1–2) | CamScanner HD de-yellowing & ruler removal, 6/4 polyphony, 18-tuplet cadenza & pedal | **44 / 44** bars · **946** notes · **99** slurs | [`.musicxml`](docs/examples/02_chopin_ballade_no1_1836_p1-2.musicxml) |
| 3 | **3-Staff Pipe Organ** | **J.S. Bach** — *Toccata & Fugue, BWV 565* (p.1–2) | Independent manuals + pedal staff, mordents, fermatas, mid-staff clef switches | **44 / 44** part-bars · **811** notes · **0** DTD errors | [`.musicxml`](docs/examples/03_bach_toccata_fugue_bwv565_p1-2.musicxml) |
| 4 | **Solo Violin Polyphony** | **H.W. Ernst** — *The Last Rose of Summer* (p.2–3) | Single-staff dual voices, left-hand pizzicato (`+`), harmonics & triple stops | **44** bars · **662** notes · **131** slurs | [`.musicxml`](docs/examples/04_ernst_last_rose_of_summer_p2-3.musicxml) |
| 5 | **SATB Choir + Lyrics** | **W.A. Mozart** — *Requiem: Dies Irae, K. 626* (p.13–14) | 4-part choir + piano reduction, syllabic Latin lyrics with cross-line hyphens | **95 / 95** part-bars · **860** notes · **5** parts | [`.musicxml`](docs/examples/05_mozart_requiem_dies_irae_k626_p13-14.musicxml) |
| 6 | **Deskewed Vintage Scan** | **P. de Sarasate** — *Zigeunerweisen, Op. 20* (p.1–2) | Skewed vintage scan deskewed via CamScanner, solo violin cadenza + piano | **64 / 64** part-bars · **886** notes · **81** slurs | [`.musicxml`](docs/examples/06_sarasate_zigeunerweisen_op20_p1-2.musicxml) |
| 7 | **Progressive Rock Band TAB** | **King Crimson** — *21st Century Schizoid Man* (p.1–3) | Strips Japanese prose, 3-verse lyrics, Alto Sax, 6-line Guitar TAB, dual Bass TAB & Drums | **6** tracks · **9** staves · **995** notes | [`.musicxml`](docs/examples/07_king_crimson_21st_century_schizoid_man_p1-3.musicxml) |
| 8 | **Dense Solo Piano** | **Maurice Ravel** — *Jeux d'eau* (p.1–2) | E major rapid 32nd/64th-note arpeggios, 4/4 to 2/4 meter shifts, 8va & clef changes | **18 / 18** bars · **652** notes · **78** slurs | [`.musicxml`](docs/examples/08_ravel_jeux_deau_p1-2.musicxml) |

<details open>
<summary><b>Click to expand / collapse all 8 Before &amp; After comparison plates</b></summary>

#### 01 · Orchestral Full Score — Stravinsky, *The Rite of Spring* (1921)
<img src="docs/assets/showcase_01_rite.jpg" alt="Stravinsky Rite of Spring 1921 comparison" width="100%" />

#### 02 · Antique First Edition (HD Cleaned) — Chopin, *Ballade No. 1, Op. 23* (1836)
<img src="docs/assets/showcase_02_chopin.jpg" alt="Chopin 1836 Ballade comparison" width="100%" />

#### 03 · 3-Staff Pipe Organ — J.S. Bach, *Toccata & Fugue in D minor, BWV 565*
<img src="docs/assets/showcase_03_bach.jpg" alt="Bach BWV 565 organ comparison" width="100%" />

#### 04 · Solo Violin Polyphony — H.W. Ernst, *The Last Rose of Summer*
<img src="docs/assets/showcase_04_ernst.jpg" alt="Ernst Last Rose solo violin comparison" width="100%" />

#### 05 · SATB Choir + Latin Lyrics — W.A. Mozart, *Requiem: Dies Irae, K. 626*
<img src="docs/assets/showcase_05_mozart.jpg" alt="Mozart Requiem Dies Irae comparison" width="100%" />

#### 06 · Deskewed Vintage Scan — P. de Sarasate, *Zigeunerweisen, Op. 20*
<img src="docs/assets/showcase_06_sarasate.jpg" alt="Sarasate Zigeunerweisen comparison" width="100%" />

#### 07 · Progressive Rock Band TAB — King Crimson, *21st Century Schizoid Man*
<img src="docs/assets/showcase_07_king_crimson.jpg" alt="King Crimson 21st Century Schizoid Man comparison" width="100%" />

#### 08 · Dense Solo Piano — Maurice Ravel, *Jeux d'eau*
<img src="docs/assets/showcase_08_ravel.jpg" alt="Ravel Jeux d'eau comparison" width="100%" />

</details>

---

## Desktop Workbench & Workflow

<p align="center">
  <img src="docs/assets/ui-home.png" alt="NoteLens Glacier Glass Desktop Workbench Home" width="100%" />
</p>

1. **External Scan Cleanup (Optional)** — Built-in CamScanner integration removes yellowing, bleed-through, perspective skew, and margin rulers from antique or photographed scores before recognition.
2. **Local Geometry Tracking & 3× Slicing** — Deterministic computer vision maps every staff, transposing key (`A`, `Bb`, `D`, `F`), and barline across pages, cutting magnified local slices for multimodal reading.
3. **Flexible Model Connection (VLM API & Parallel Agents)** — Connect any OpenAI-compatible, Gemini, Claude, or self-hosted multimodal API in Settings for one-click runs, or delegate local page slices to desktop AI Agents. When processing multi-page books, you can launch **multiple Agents in parallel across pages** according to your quota to multiply speed several-fold.
4. **Beat Conservation & MusicXML 4.0 Validation** — Every measure is verified for beat conservation, voice alignment, slur closure, and strict MusicXML 4.0 DTD compliance.

### Side-by-Side Proofreading, Optical Erase & Offline Playback

<p align="center">
  <img src="docs/assets/ui-preview-compare.png" alt="NoteLens Side-by-Side Original Scan Compare and 22-Part Inspector" width="100%" />
</p>

- **Three Live Views**: switch between continuous **Score View**, **Side-by-Side Original Scan Compare**, and **Optical Erase Overlay** to inspect every measure against the original print.
- **Built-in Playback & Export**: click anywhere on the engraved score for offline multi-track playback (`WebMscore` + `MuseScore_General_HQ.sf3`), circle regions for AI spot polish, or export full score `.musicxml`, individual part ZIPs, and `.wav` audio.

---

## Model Transparency & Measured Speed

- **Model used for showcase examples**: All 8 showcase scores above were transcribed with **Gemini 4 Neon**.
- **Software cost**: NoteLens is open-source and free (`AGPL-3.0`); you only use your own model quota or API key.
- **Measured single-page serial speed**:
  - Solo, chamber, vocal, and organ scores: **~7–11 minutes / page** (2-page complete run ~14–23 minutes).
  - Dense 22-part orchestral full scores (*The Rite of Spring*, 67 slice units): **~14 minutes / page** (3-page complete run ~43 minutes).
- **Multi-Agent parallel speedup**: For full multi-page scores, launch multiple Agents concurrently on different pages based on your quota to accelerate total turnaround by several times.
- **Model selection advice**: Reading accuracy on dense multi-voice scores varies considerably across vision models. Choose models with strong multimodal visual precision for best results.

---

## Quick Start

Runs on **CPU-only** computers (no NVIDIA GPU needed).

### Windows Portable Build (Recommended — Ready to Run)

Download **`NoteLens-v1.0.0-win64-portable.zip`** from [GitHub Releases](https://github.com/2033672081-glitch/NoteLens/releases), extract to any folder, and double-click **`NoteLens.exe`**.

### macOS Apple Silicon (M1–M4) Portable Build (Ready to Run)

Download **`NoteLens-v1.0.0-macos-arm64-portable.zip`** from [GitHub Releases](https://github.com/2033672081-glitch/NoteLens/releases), unzip, and double-click **`NoteLens.app`** (or `启动NoteLens.command` to view live logs). On first launch, if macOS Gatekeeper warns about an unsigned open-source app, right-click `NoteLens.app` → **Open** (or run `xattr -cr NoteLens` in Terminal).

Both portable builds include an embedded Python 3.12 runtime, `Copista` local anchor weights, and the `MuseScore_General_HQ.sf3` offline SoundFont — no Python installation needed.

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

- **Local anchor weights** (`Copista-28m` / `Copista-2m`): already bundled in the Windows portable release; when running from source, download in the Settings drawer (supports custom mirrors such as `https://hf-mirror.com`).
- **Offline HQ SoundFont**: already bundled in the Windows portable release; for source runs, see [`app/static/soundfonts/README.md`](app/static/soundfonts/README.md).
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
