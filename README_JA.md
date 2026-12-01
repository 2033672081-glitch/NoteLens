<div align="center">

<img src="app/static/notelens-icon.svg" alt="NoteLens Icon" width="76" height="76" />

# NoteLens

**オーケストラ総譜・古版楽譜・パイプオルガン・合唱・ロックバンド TAB まで、複雑な楽譜を高精度な MusicXML 4.0 へ変換するオープンソース OMR ワークベンチ。**

[English](README.md) · [简体中文](README_ZH.md) · [日本語](README_JA.md)

[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-09655d.svg)](LICENSE)
[![Release v1.0.0](https://img.shields.io/badge/Release-v1.0.0_Portable-0d9488.svg)](https://github.com/2033672081-glitch/NoteLens/releases)
[![MusicXML 4.0](https://img.shields.io/badge/Output-MusicXML_4.0-16191B.svg)](docs/examples/)
[![UI Languages: 10](https://img.shields.io/badge/UI_Languages-10-5E5953.svg)](#多言語対応)

</div>

<p align="center">
  <img src="docs/assets/hero-showcase.png" alt="NoteLens ストラヴィンスキー 春の祭典 1921 原譜と MusicXML 4.0 対照" width="100%" />
</p>

## 特徴と処理パイプライン

NoteLens は、**ローカル決定論的ジオメトリエンジン**（五線追跡、移調楽器判定、小節線スライス、拍値整合性および MusicXML 4.0 DTD 検証）と**高性能マルチモーダル視覚モデル**（手持ちの VLM API またはデスクトップ AI エージェント連携）を組み合わせています。

1. **古版スキャン前処理（任意）**：外部アプリ（CamScanner）連携により、黄ばみ・傾き・定規付きの古版スキャンを鮮明な白黒譜面へ整えます。
2. **ローカル定軌・3 倍拡大スライス**：五線座標と小節線を正確に検出し、高倍率スライスを生成して視覚モデルへ渡します。
3. **API 連携・マルチエージェント並列高速化**：OpenAI 互換・Gemini・Claude などの VLM API によるワンクリック実行に加え、外部デスクトップ AI エージェントによる**複数ページ同時並列処理**に対応し、クォータに応じて処理速度を数倍に引き上げられます。
4. **並べて比較・光学ワイプ・オフライン再生**：原譜との並べて表示、光学ワイプ重ね合わせ検証、ローカル WebMscore によるクリック再生と `.wav` / パート譜書き出しを備えています。

---

## 代表的な検証サンプル（紹介動画準拠・8 ジャンル）

以下は紹介動画で公開している代表的なテストサンプルです（**Gemini 4 Neon** 連携で変換、`docs/examples/` に全 8 曲の `.musicxml` を収録）。

| # | ジャンル | 代表サンプル | 主な再現内容 | 検証結果 | サンプル |
|---:|---|---|---|---|---|
| 1 | **大編成オーケストラ総譜** | **ストラヴィンスキー**《春の祭典》（1921, P1–3） | 22 パート移調総譜、ファゴット・テノール記号、16 段交差木管・弦楽 | **858 / 858** パート小節一致・DTD 異常 **0** | [`.musicxml`](docs/examples/01_stravinsky_rite_of_spring_1921_p1-3.musicxml) |
| 2 | **19 世紀初版（HD 補正）** | **ショパン**《バラード第 1 番 Op. 23》（1836, P1–2） | 黄ばみ・定規除去、6/4 ポリフォニー、18 連符カデンツァ・ペダル | **44 / 44** 小節・**946** 音符・**99** スラー | [`.musicxml`](docs/examples/02_chopin_ballade_no1_1836_p1-2.musicxml) |
| 3 | **3 段パイプオルガン** | **J.S. バッハ**《トッカータとフーガ BWV 565》（P1–2） | 手鍵盤 2 段＋足鍵盤分離、装飾音・フェルマータ・途中音部記号変更 | **44 / 44** パート小節・**811** 音符・DTD 異常 **0** | [`.musicxml`](docs/examples/03_bach_toccata_fugue_bwv565_p1-2.musicxml) |
| 4 | **無伴奏ヴァイオリン複声** | **エルンスト**《夏の名残のばら》（P2–3） | 単段 2 声部ポリフォニー、左手ピッツィカート（`+`）、フラジオレット | **44** 小節・**662** 音符・**131** スラー | [`.musicxml`](docs/examples/04_ernst_last_rose_of_summer_p2-3.musicxml) |
| 5 | **SATB 混声合唱＋歌詞** | **モーツァルト**《レクイエム：怒りの日 K. 626》（P13–14） | 混声 4 部＋ピアノ伴奏、ラテン語シラブル歌詞とハイフン結合 | **95 / 95** パート小節・**860** 音符・**5** パート | [`.musicxml`](docs/examples/05_mozart_requiem_dies_irae_k626_p13-14.musicxml) |
| 6 | **傾き補正スキャン** | **サラサーテ**《ツィゴイネルワイゼン Op. 20》（P1–2） | 傾いた旧スキャンを補正し、独奏ヴァイオリンとピアノ伴奏を同期 | **64 / 64** パート小節・**886** 音符・**81** スラー | [`.musicxml`](docs/examples/06_sarasate_zigeunerweisen_op20_p1-2.musicxml) |
| 7 | **プログレ・ロック TAB** | **King Crimson**《21st Century Schizoid Man》（P1–3） | 日本語解説を自動除外、3 番歌詞・サックス・ギター 6 線 / ベース 4 線 TAB・ドラム | **6** トラック **9** 段・**995** 音符 | [`.musicxml`](docs/examples/07_king_crimson_21st_century_schizoid_man_p1-3.musicxml) |
| 8 | **高密度ピアノ独奏** | **ラヴェル**《水の戯れ》（P1–2） | ホ長調 32/64 分アルペジオ、4/4→2/4 変拍子、8va と頻繁な譜表切替 | **18 / 18** 小節・**652** 音符・**78** スラー | [`.musicxml`](docs/examples/08_ravel_jeux_deau_p1-2.musicxml) |

<p align="center">
  <img src="docs/assets/ui-home.png" alt="NoteLens ホーム画面" width="100%" />
</p>

<p align="center">
  <img src="docs/assets/ui-preview-compare.png" alt="NoteLens 原譜比較・プレビュー画面" width="100%" />
</p>

---

## モデル・所要時間の目安

- **検証使用モデル**：上記サンプルはすべて **Gemini 4 Neon** との連携で作成しています。
- **ソフトウェア費用**：NoteLens 本体はオープンソース・無料（AGPL-3.0）です（自身の API / モデルクォータのみ消費）。
- **単一ページ直列処理の目安**：独奏・室内楽・合唱は約 **7–11 分 / ページ**、22 パート大編成総譜（《春の祭典》）は約 **14 分 / ページ**。複数ページを扱う際はマルチエージェント並列実行により数倍高速化できます。
- **モデル選定のヒント**：高密度譜面の読譜精度はモデル間で差が大きいため、マルチモーダル視覚性能の高いモデルの利用をおすすめします。

---

## クイックスタート（CPU のみで動作）

### Windows / macOS（Apple Silicon M1–M4）ポータブル版（おすすめ・Python 不要）

[GitHub Releases](https://github.com/2033672081-glitch/NoteLens/releases) からお使いの OS 向け ZIP をダウンロードして解凍します（組み込み Python 3.12、`Copista` 学習済み重み、オフライン音源 `MuseScore_General_HQ.sf3` 同梱）：

- **Windows**：**`NoteLens-v1.0.0-win64-portable.zip`** → **`NoteLens.exe`** をダブルクリック
- **macOS (M1–M4)**：**`NoteLens-v1.0.0-macos-arm64-portable.zip`** → **`NoteLens.app`** を右クリックして「開く」（初回のみ Gatekeeper 解除のため `xattr -cr NoteLens` も利用可）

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
