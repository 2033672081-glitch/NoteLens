<div align="center">

<img src="app/static/notelens-icon.svg" alt="NoteLens Icon" width="76" height="76" />

# NoteLens

**五線譜 PDF・楽譜画像から、64 ページのオーケストラ総譜やロックバンド TAB まで高精度な MusicXML 4.0 ＆ MIDI（`.mid`）へ変換するオープンソース OMR ワークベンチ。**

[English](README.md) · [简体中文](README_ZH.md) · [日本語](README_JA.md)

[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-09655d.svg)](LICENSE)
[![Release v1.1.2](https://img.shields.io/badge/Release-v1.1.2_Portable-0d9488.svg)](https://github.com/2033672081-glitch/NoteLens/releases)
[![Output: MusicXML 4.0 & MIDI](https://img.shields.io/badge/Output-MusicXML_4.0_%26_MIDI-16191B.svg)](docs/examples/)
[![UI Languages: 10](https://img.shields.io/badge/UI_Languages-10-5E5953.svg)](#多言語対応)

</div>

> **v1.1.2 · デスクトップエージェントの更新**
>
> 小節線、拍子、記号の照合を強化しました。拍数や楽譜の構造に重大な問題がある場合は自動送信を停止します。フォルダー全体を展開し、Windows は NoteLens.exe、Apple Silicon 搭載 Mac は NoteLens.app を開いて、新しい指示を生成してください。[更新手順](docs/agent-review.md)
>
> [Windows x64](https://github.com/2033672081-glitch/NoteLens/releases/download/v1.1.2/NoteLens-v1.1.2-win64-portable.zip) · [Mac (Apple Silicon)](https://github.com/2033672081-glitch/NoteLens/releases/download/v1.1.2/NoteLens-v1.1.2-macos-arm64-portable.zip)

<p align="center">
  <img src="docs/assets/showcase_00_sibelius_64p.jpg" alt="NoteLens シベリウス交響曲第5番 64ページ総譜と MusicXML 4.0 対照" width="100%" />
</p>

## 特徴と処理パイプライン

NoteLens は、**ローカル決定論的ジオメトリエンジン**（五線追跡、移調楽器判定、小節線スライス、拍値整合性および MusicXML 4.0 DTD 検証）と**高性能マルチモーダル視覚モデル**（手持ちの VLM API またはデスクトップ AI エージェント連携）を組み合わせています。

- **音楽情報を丸ごと再現**：音高・リズムだけでなく、スラー、強弱記号、アーティキュレーション、歌詞、音楽用語まで保持します。
- **音楽記号の確認**　スラー、強弱記号、アーティキュレーション、歌詞、発想標語を原譜と照合できます。
- **ワンクリックで MusicXML 4.0 ＆ MIDI 書き出し（v1.0.2）**：ローカル WebMscore によりオフライン試聴、原譜との光学ワイプ比較に加え、標準 MusicXML 4.0、MIDI（`.mid`）、パート譜、`.wav` 書き出しに対応します。
- **マルチエージェント並列高速化**：複数ページの総譜を扱う際、複数エージェントを並列起動して所要時間を数倍短縮できます。

---

## 代表的な検証サンプル（紹介動画準拠・8 作品）

以下は紹介動画で公開している代表的なテストサンプルです（**Gemini 4 Neon** 連携で変換、`docs/examples/` に全作品の `.musicxml` を収録。シベリウスは **64 ページ全楽章**、ラヴェル《水の戯れ》は **13 ページ全曲**）。

| # | ジャンル | 代表サンプル | 主な再現内容 | 検証結果 | サンプル |
|---:|---|---|---|---|---|
| 1 | **長編交響曲総譜（全楽章）** | **シベリウス**《交響曲第 5 番》第 1 楽章（**全 64 ページ**） | 21 パート移調総譜、12/8↔3/4 変拍子、中間 21 段全奏転調、16 分 53 秒連続変換 | **536 / 536** 小節・**21,050** 音符・**9.92 MB** | [`.musicxml`](docs/examples/00_sibelius_symphony5_mvt1_64p.musicxml) |
| 2 | **大編成オーケストラ総譜** | **ストラヴィンスキー**《春の祭典》（1921, P1–3） | 22 パート移調総譜、ファゴット・テノール記号、16 段交差木管・弦楽、仏語記号標準化 | **858 / 858** パート小節一致・DTD 異常 **0** | [`.musicxml`](docs/examples/01_stravinsky_rite_of_spring_1921_p1-3.musicxml) |
| 3 | **3 段パイプオルガン** | **J.S. バッハ**《トッカータとフーガ BWV 565》（P1–2） | 手鍵盤 2 段＋足鍵盤分離、装飾音・フェルマータ・途中音部記号変更 | **44 / 44** パート小節・**811** 音符・DTD 異常 **0** | [`.musicxml`](docs/examples/03_bach_toccata_fugue_bwv565_p1-2.musicxml) |
| 4 | **無伴奏ヴァイオリン複声** | **エルンスト**《夏の名残のばら》（P2–3） | 単段 2 声部ポリフォニー、左手ピッツィカート（`+`）、フラジオレット | **44** 小節・**662** 音符・**131** スラー | [`.musicxml`](docs/examples/04_ernst_last_rose_of_summer_p2-3.musicxml) |
| 5 | **SATB 混声合唱＋歌詞** | **モーツァルト**《レクイエム：怒りの日 K. 626》（P13–14） | 混声 4 部＋ピアノ伴奏、ラテン語シラブル歌詞とハイフン結合 | **95 / 95** パート小節・**860** 音符・**5** パート | [`.musicxml`](docs/examples/05_mozart_requiem_dies_irae_k626_p13-14.musicxml) |
| 6 | **傾き補正スキャン** | **サラサーテ**《ツィゴイネルワイゼン Op. 20》（P1–2） | 傾いた旧スキャンを補正し、独奏ヴァイオリンとピアノ伴奏を同期 | **64 / 64** パート小節・**886** 音符・**81** スラー | [`.musicxml`](docs/examples/06_sarasate_zigeunerweisen_op20_p1-2.musicxml) |
| 7 | **プログレ・ロック TAB** | **King Crimson**《21st Century Schizoid Man》（P1–3） | 日本語解説を自動除外、3 番歌詞・サックス・ギター 6 線 / ベース 4 線 TAB・ドラム | **6** トラック **9** 段・**995** 音符 | [`.musicxml`](docs/examples/07_king_crimson_21st_century_schizoid_man_p1-3.musicxml) |
| 8 | **高密度ピアノ独奏（全曲）** | **ラヴェル**《水の戯れ》（**全 13 ページ**） | ホ長調 32/64 分アルペジオ、4/4↔2/4 変拍子、8va、頻繁な譜表切替・仏語表情記号 | **88 / 88** 小節・**4,313** 音符・**472** スラー | [`.musicxml`](docs/examples/08_ravel_jeux_deau_full.musicxml) |

<p align="center">
  <img src="docs/assets/ui-home.png" alt="NoteLens ホーム画面" width="100%" />
</p>

<p align="center">
  <img src="docs/assets/ui-preview-midi.jpg" alt="NoteLens プレビュー・試聴・ワンクリック MusicXML / MIDI 書き出し画面" width="100%" />
</p>

---

## モデル・所要時間の目安

- **検証使用モデル**：上記サンプルはすべて **Gemini 4 Neon** との連携で作成しています。
- **ソフトウェア費用**：NoteLens 本体はオープンソース・無料（AGPL-3.0）です（自身の API / モデルクォータのみ消費）。
- **単一ページ直列処理の目安**：独奏・室内楽・合唱は約 **7–11 分 / ページ**、22 パート大編成総譜（《春の祭典》）は約 **14 分 / ページ**。複数ページを扱う際はマルチエージェント並列実行により数倍高速化できます。
- **モデル選定のヒント**：高密度譜面の読譜精度はモデル間で差が大きいため、マルチモーダル視覚性能の高いモデル（Gemini / Claude / GPT 等）の利用をおすすめします。
- **軽量モデル対応状況（Beta・調整中）**：軽量モデル向け高精度モード（`--profile workbuddy`、DeepSeek / Qwen 等）は現在も継続調整中であり、まだ完全対応には至っていません。安定した結果が必要な場合は標準の強モデルモードをご利用ください。

---

## クイックスタート（CPU のみで動作）

### Windows ポータブル版（おすすめ・Python 不要）

[GitHub Releases](https://github.com/2033672081-glitch/NoteLens/releases) から **`NoteLens-v1.1.2-win64-portable.zip`** をダウンロードして解凍し、**`NoteLens.exe`** をダブルクリックするとデスクトップアプリがそのまま起動します（組み込み Python 3.12、`Copista` 学習済み重み、`BACHI` 和声モデル重み、オフライン音源 `MuseScore_General_HQ.sf3` 同梱）。

### macOS / Linux（ソース実行・Python 3.11+）

```bash
git clone https://github.com/2033672081-glitch/NoteLens.git
cd NoteLens
chmod +x start.sh
./start.sh
```

### Windows（ソース実行・Python 3.11+）

```powershell
git clone https://github.com/2033672081-glitch/NoteLens.git
cd NoteLens
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
$env:PYTHONUTF8 = "1"
$env:PYTHONPATH = "$PWD;$PWD\vendor\copisteria\src"
.\.venv\Scripts\python -X utf8 -m uvicorn app.server:app --host 127.0.0.1 --port 8000
```

---

## 多言語対応

UI および Step 2 / Step 3 画像上のラベルまで **10 言語**に対応（MusicXML の `<part-name>` は常に標準英語または原譜表記を維持）：

`English` · `简体中文` · `繁體中文` · `日本語` · `한국어` · `Français` · `Español` · `Русский` · `Italiano` · `العربية (RTL)`

---

## ライセンス

**GNU Affero General Public License v3.0 (AGPL-3.0)** — 詳細は [`LICENSE`](LICENSE) を参照してください。
