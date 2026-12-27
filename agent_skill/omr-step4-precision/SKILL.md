---
name: omr-step4-precision
description: Weak-Model High-Precision Mode for Step 4 OMR + Step 5 MusicXML synthesis. Strict zero-improvisation execution contract using 1-2 bar ultra-zoomed windows (auto 1-bar on dense scores), concise English cheat-sheet, Per-Bar Mark Radar, and echo-summary + mark-omission verification.
---

## Resume and final review (applies to every profile)
Use the interpreter and paths from the generated command (on macOS/Linux use the active environment and colon-separated PYTHONPATH). All parallel counts are optional. Use serial execution at any size if needed. A prepared run resumes with status --brief, without re-preparing. Prioritize first_required_retry, then first_pending. Correct local warnings and continue until all windows are present.
Read each clean image before comparing the draft. Inspect meter_strips and key_clef_summary against the page. Write the verified time_sig on the first bar of EVERY window and every change. Use attributes_changes with staff, at_event_idx=0 and fifths for key changes. Check tuplets, accidentals, cue notes, multirests, dots, ties and slurs separately. Preserve genuine pickups and free passages. Never force a fit by changing notes, inventing meters or hiding barlines. Resolve first_quality_repair from the original. If a grid is wrong, fix Step 3 once, prepare again and reread renumbered windows. When evidence is insufficient report the exact unresolved window and preserve progress.

For pages containing notes write a UTF-8 JSON object following evidence_schema, keyed by window number as a string. Each sounding window requires one sounding bar m, its meter, a specific detail including a pitch or beat number, the whole window's marks categories and key_changes (ordered fifths). Use verified_absent=true only after checking both margins, and free_reason for free meter. For rest-only pages use a detailed note. Generic checklists are rejected.

Before compile, after all saves and patches, run marks-review --run-dir "<run_dir>". Verify the page and its windows visually against saved_marks, including all printed musical words, technique and articulation, dynamics, wedges, slurs, and suspicious rests. Correct omissions via save, then refresh marks-review. Confirm each visually checked page with --confirm PAGE --token TOKEN --evidence "<page-review.json>". A changed page must be checked again. Never auto-confirm. Compile only once ready_to_compile is true and remaining checks are complete. Report residual warnings as draft issues.

# OMR Step 4 (Weak-Model Precision Profile) — Strict Zero-Improvisation Protocol

This profile is designed for **lightweight / weaker vision models**. Follow **ONLY** the allowed whitelist below mechanically with zero extra actions.

## Strict Execution Contract (Whitelist ONLY — Zero Improvisation)

**ALLOWED actions (the ONLY 5 things you may do):**
1. Read this `SKILL.md` and the concise cheat-sheet `<PROJECT_ROOT>\app\step4_omr\prompts\step4_read_skill_precision.md` (do NOT read the long standard spec).
2. For a fresh run only, run `agent_step4_cli prepare --profile precision` and read `manifest.json`.
3. For each pending window (strictly 1 window at a time), read ONLY `prompt_path`, `zoom_clean_path` (zoomed original engraving — PRIMARY ground truth), and `anchored_path` (colored staff-line guide).
4. Write **compact single-line JSON** to a unique temp file and run `agent_step4_cli save`, then inspect `needs_fix`, `octave_shift_check`, `mark_omission_alerts`, and `echo_summary` against `zoom_clean_path` (max 2 retries per window; NEVER stop or abort on a residual beat warning).
5. Finish `marks-review` as described above and run `agent_step4_cli status` (confirm `pending_windows == 0`), run `agent_step4_cli compile` (even if reviewed windows still carry a minor residual beat warning after 2 retries, proceed after marks-review), and report the result.

**ABSOLUTELY FORBIDDEN (do NONE of these):**
1. **BLIND-CLIENT / NO-VISION EARLY STOP**: On the very first image you view, check whether your image viewer tool returns actual visible pixels. If it returns ONLY a file path, blob ID, metadata stub, or placeholder text without visible image content — or your active model lacks native vision — **STOP IMMEDIATELY**; NEVER guess notes from filenames or musical memory, and tell the user this desktop client cannot view score images.
2. **NEVER call `WebSearch`, `WebFetch`, or any browser/internet tool** to search scores or titles — 100% of notes must come strictly from the local engraved images.
3. **NEVER write Python/PIL image-cropping scripts**, custom validators, or benchmark scripts — `prepare --profile precision` already slices ultra-dense bars into crisp 1-bar images and normal dense units into 1–2 bar zoomed windows.
4. **NEVER edit or read `.py` source files** under `<PROJECT_ROOT>`, and **NEVER run `ls`/`grep`** to explore folders — every exact path is inside `manifest.json` (leftover files in `agent_windows/` from other profiles are ignored automatically by `compile`).
5. **Optional parallel subagent rule (matches Handoff Prompt)**:
   - If `pending_windows <= 4`: process every window directly in sequence.
   - If `5–12`: spawn **2–3 parallel subagents** (3–4 windows each) if your environment supports parallel subagents (otherwise run sequentially).
   - If `> 12` and concurrency is available: spawn **3–5 parallel subagents** (4–6 windows each, relay batches until done).
   - **NEVER spawn a review-only subagent.**

## Environment Setup

On Windows, run Python commands from `<PROJECT_ROOT>` using the project's portable runtime:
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
2. Verify beat totals per voice (NEVER invent an unprinted time signature like `5/4` or `6/4` to absorb miscounted subdivisions — always recount in the printed meter); obey **MusicXML `8va` polarity** (`8va` = `"shift_type":"down"`, `8vb` = `"shift_type":"up"`, end hook = `"stop"`, and set `exit_state.octave_shift` if it genuinely continues across windows) and **two-note alternating tremolo syntax** (beams between two notes/chords -> printed full-span `type` + `"tremolo":3,"tremolo_type":"start"/"stop"`, never two `"single"` tremolos); write **compact single-line JSON** following the 4 templates in the cheat-sheet to a unique temp file and run:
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
Confirm `pending_windows == 0`, then finish marks-review and proceed to Stage 4 `compile` (even if reviewed windows still carry a minor residual beat warning after 2 retries; report them at the end).

### Stage 4 — Compile, Step 5 Full-Score Synthesis & Integrity Audit
Run:
```powershell
python -X utf8 -m app.agent_step4_cli compile --run-dir "<RUN_DIR>" [--pages "<PAGES>"]
```
Report beat exact rate, DTD violations, `integrity_audit`, any residual bar warnings, and exported full-score / part paths (auto-synced to `http://127.0.0.1:8000` Tab 5).
