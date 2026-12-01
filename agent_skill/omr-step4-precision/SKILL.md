---
name: omr-step4-precision
description: Weak-Model High-Precision Mode for Step 4 OMR + Step 5 MusicXML synthesis. Strict zero-improvisation execution contract using 1-2 bar ultra-zoomed windows (auto 1-bar on dense scores), concise English cheat-sheet, Per-Bar Mark Radar, and echo-summary + mark-omission verification.
---

# OMR Step 4 (Weak-Model Precision Profile) — Strict Zero-Improvisation Protocol

This profile is designed for **lightweight / weaker vision models**. Follow **ONLY** the allowed whitelist below mechanically with zero extra actions.

## Strict Execution Contract (Whitelist ONLY — Zero Improvisation)

**ALLOWED actions (the ONLY 5 things you may do):**
1. Read this `SKILL.md` and the concise cheat-sheet `<PROJECT_ROOT>\app\step4_omr\prompts\step4_read_skill_precision.md` (do NOT read the long standard spec).
2. Run `agent_step4_cli prepare --profile precision` and read `manifest.json`.
3. For each pending window (strictly 1 window at a time), read ONLY `prompt_path`, `zoom_clean_path` (zoomed original engraving — PRIMARY ground truth), and `anchored_path` (colored staff-line guide).
4. Write **compact single-line JSON** to a unique temp file and run `agent_step4_cli save`, then inspect `needs_fix`, `octave_shift_check`, `mark_omission_alerts`, and `echo_summary` against `zoom_clean_path` (max 2 retries per window; NEVER stop or abort on a residual beat warning).
5. Run `agent_step4_cli status` (confirm `pending_windows == 0`), run `agent_step4_cli compile` (even if 1–2 windows still carry a minor residual beat warning after 2 retries, proceed directly to compile), and report the result.

**ABSOLUTELY FORBIDDEN (do NONE of these):**
1. **NEVER call `WebSearch`, `WebFetch`, or any browser/internet tool** to search scores or titles — 100% of notes must come strictly from the local engraved images.
2. **NEVER write Python/PIL image-cropping scripts**, custom validators, or benchmark scripts — `prepare --profile precision` already slices ultra-dense bars into crisp 1-bar images and normal dense units into 1–2 bar zoomed windows.
3. **NEVER edit or read `.py` source files** under `<PROJECT_ROOT>`, and **NEVER run `ls`/`grep`** to explore folders — every exact path is inside `manifest.json` (leftover files in `agent_windows/` from other profiles are ignored automatically by `compile`).
4. **Strict subagent threshold**:
   - If `pending_windows <= 12`: **NEVER spawn any subagent** — execute every window sequentially yourself and `compile`.
   - If `pending_windows > 12` and your environment supports parallel subagents: relay in small batches of **2–3 subagents max** (6–8 windows each) until all windows finish, then `compile`. **NEVER spawn a review-only subagent.**

## Environment Setup

Always run Python commands from `<PROJECT_ROOT>` using the project's portable runtime:
- Environment variables: `PYTHONUTF8=1`, `PYTHONPATH=<PROJECT_ROOT>;<PROJECT_ROOT>\vendor\copisteria\src`
- Python executable: `<PROJECT_ROOT>\runtime\python\python.exe`

## Exact 4-Stage Workflow

### Stage 1 — Read Cheat-Sheet & Prepare Ultra-Zoomed Windows
1. Read `<PROJECT_ROOT>\app\step4_omr\prompts\step4_read_skill_precision.md` (skip the long standard spec).
2. Run:
   ```powershell
   python -X utf8 -m app.agent_step4_cli prepare --profile precision [--run-dir "<RUN_DIR>"] [--pages "<PAGES>"]
   ```
   Read `step4_omr/agent_tasks/manifest.json`.

### Stage 2 — Strict 1-Window-at-a-Time Pipeline (NEVER Batch-Open Images Upfront, NEVER Abort Early)
Skip already-saved windows. For each pending window (**complete and `save` window N BEFORE opening window N+1**):
1. Read `prompt_path` (pay attention to the **Per-Bar Mark Radar** and high key-signature alerts), view `zoom_clean_path` (**PRIMARY ground truth**) and `anchored_path` (colored staff-line guide).
2. Verify beat totals per voice; obey **MusicXML `8va` polarity** (`8va` = `"shift_type":"down"`, `8vb` = `"shift_type":"up"`, end hook = `"stop"`) and **two-note alternating tremolo syntax** (beams between two notes/chords -> printed full-span `type` + `"tremolo":3,"tremolo_type":"start"/"stop"`, never two `"single"` tremolos); write **compact single-line JSON** following the 4 templates in the cheat-sheet to a unique temp file and run:
   ```powershell
   python -X utf8 -m app.agent_step4_cli save --run-dir "<RUN_DIR>" <unit_key> <window_file> <tmp_json_path>
   ```
3. **Check `needs_fix`, `octave_shift_check`, and `tremolo_check` immediately**:
   - If `needs_fix == true` (beat mismatch, missing/extra measures, TAB math check, drums, chords, schema, unpaired tremolo, missing staff, lazy rest) or `octave_shift_check`/`tremolo_check` flags an issue, re-read `zoom_clean_path`, fix, and re-save (max 2 retries per window). If a minor beat warning remains after 2 retries, **NEVER abort or stop early** — keep your best transcription and proceed to the next window.
4. **Cross-check `mark_omission_alerts` and `echo_summary` against `zoom_clean_path`**:
   - If `mark_omission_alerts` flags missing notes (`note_count_drop`), mid-bar clefs, accidentals/naturals (`♮`), slurs/ties, dynamics/wedges, articulations, grace notes, or lyrics, verify on `zoom_clean_path` and patch + re-save (if visually absent on the engraving, proceed to the next window).

### Stage 3 — Verify 100% Completion
Run:
```powershell
python -X utf8 -m app.agent_step4_cli status --run-dir "<RUN_DIR>"
```
Confirm `pending_windows == 0`, then proceed immediately to Stage 4 `compile` (even if 1–2 windows still carry a minor residual beat warning after 2 retries; report them at the end).

### Stage 4 — Compile, Step 5 Full-Score Synthesis & Integrity Audit
Run:
```powershell
python -X utf8 -m app.agent_step4_cli compile --run-dir "<RUN_DIR>" [--pages "<PAGES>"]
```
Report beat exact rate, DTD violations, `integrity_audit`, any residual bar warnings, and exported full-score / part paths (auto-synced to `http://127.0.0.1:8000` Tab 5).
