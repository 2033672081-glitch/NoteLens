---
name: omr-step4-high
description: Execute Step 4 ('high' preset, dual-image 5-Layer OMR) and Step 5 full-score MusicXML synthesis on a locally prepared sheet-music run using any desktop Agent's native vision, file, and shell tools — zero external API key or MCP setup required.
---

## Resume and final review (applies to every profile)
Use the interpreter and paths from the generated command (on macOS/Linux use the active environment and colon-separated PYTHONPATH). All parallel counts are optional. Use serial execution at any size if needed. A prepared run resumes with status --brief, without re-preparing. Prioritize first_required_retry, then first_pending. Correct local warnings and continue until all windows are present.
Read each clean image before comparing the draft. Inspect meter_strips and key_clef_summary against the page. Write the verified time_sig on the first bar of EVERY window and every change. Use attributes_changes with staff, at_event_idx=0 and fifths for key changes. Check tuplets, accidentals, cue notes, multirests, dots, ties and slurs separately. Preserve genuine pickups and free passages. Never force a fit by changing notes, inventing meters or hiding barlines. Resolve first_quality_repair from the original. If a grid is wrong, fix Step 3 once, prepare again and reread renumbered windows. When evidence is insufficient report the exact unresolved window and preserve progress.

For pages containing notes write a UTF-8 JSON object following evidence_schema, keyed by window number as a string. Each sounding window requires one sounding bar m, its meter, a specific detail including a pitch or beat number, the whole window's marks categories and key_changes (ordered fifths). Use verified_absent=true only after checking both margins, and free_reason for free meter. For rest-only pages use a detailed note. Generic checklists are rejected.

Before compile, after all saves and patches, run marks-review --run-dir "<run_dir>". Verify the page and its windows visually against saved_marks, including all printed musical words, technique and articulation, dynamics, wedges, slurs, and suspicious rests. Correct omissions via save, then refresh marks-review. Confirm each visually checked page with --confirm PAGE --token TOKEN --evidence "<page-review.json>". A changed page must be checked again. Never auto-confirm. Compile only once ready_to_compile is true and remaining checks are complete. Report residual warnings as draft issues.

# OMR Step 4 (`high` Preset) — Strict Zero-Improvisation Protocol

Use this skill when the user has finished Steps 1–3 in the local NoteLens workbench (`http://127.0.0.1:8000`) and wants you to transcribe the score into MusicXML 4.0 at `high` precision.

## Strict Execution Contract (Follow ONLY These Actions — ZERO Improvisation)

**ALLOWED actions (the ONLY 5 things you may do):**
1. Read this `SKILL.md` and `<PROJECT_ROOT>\app\step4_omr\prompts\step4_read_skill.md`.
2. For a fresh run only, run `agent_step4_cli prepare` and read `manifest.json`.
3. For each pending window, read ONLY `prompt_path`, `zoom_clean_path`, and `anchored_path`.
4. Write compact single-line JSON to a unique temp file and run `agent_step4_cli save` (also re-check and re-save if `needs_fix == true` or `octave_shift_check` flags a polarity error).
5. Finish `marks-review` as described above and run `agent_step4_cli status` (confirm `pending_windows == 0`), run `agent_step4_cli compile` (even if reviewed windows still carry a minor beat warning after 2 retries, proceed to compile), and report the result.

**ABSOLUTELY FORBIDDEN (do NONE of these):**
1. **BLIND-CLIENT / NO-VISION EARLY STOP**: On the very first image you view, check whether your image viewer tool returns actual visible pixels. If it returns ONLY a file path, blob ID, metadata stub, or placeholder text without visible image content — or your active model lacks native vision — **STOP IMMEDIATELY**; NEVER guess notes from filenames or musical memory, and tell the user this desktop client cannot view score images.
2. **NEVER call `WebSearch`, `WebFetch`, or any browser/internet tool** to look up scores, titles, or editions — 100% of notes must come strictly from the local engraved images.
3. **NEVER write Python/PIL image-cropping scripts**, custom validation scripts, or benchmark scripts — `zoom_clean_path` & `anchored_path` are already zoomed, and `save` + `compile` already run complete verification.
4. **NEVER edit or read `.py` source files** under `<PROJECT_ROOT>`, and **NEVER run `ls`/`grep`** to explore folders — every exact path is already inside `manifest.json` (leftover files from other profiles in `agent_windows/` are ignored automatically by `compile`).
5. **Optional parallel subagent rule (matches Handoff Prompt — Short-Batch Relay)**:
   - If `pending_windows <= 3`: process every window directly in sequence.
   - If `4–8`: spawn **2–3 parallel subagents** (disjoint units/pages) if your environment supports parallel subagents (otherwise run sequentially).
   - If `9–20` and concurrency is available: spawn **3–5 parallel subagents** (`<= 6` windows each).
   - If `> 20` and concurrency is available: keep **4–6 concurrent parallel subagents** running in **short relay batches of 8–10 windows per subagent** (NEVER assign `> 12` windows to one subagent — accumulating 40–100+ high-res images in one subagent context makes later turns 4–5× slower; when a wave finishes, immediately launch the next disjoint 8–10 window wave until `pending_windows == 0`).
   - **NEVER spawn a "review/verify-only" subagent.**

## Environment Setup

On Windows, run Python commands with the project's portable runtime (from the project root `<PROJECT_ROOT>` specified in the user's handoff prompt):
- Python executable: `<PROJECT_ROOT>\runtime\python\python.exe`
- Environment variables:
  - `PYTHONUTF8=1`
  - `PYTHONPATH=<PROJECT_ROOT>;<PROJECT_ROOT>\vendor\copisteria\src`

## Exact 4-Stage Workflow

### Stage 1 — Prepare Windows (`$0` Local Step 4a)
1. Read `<PROJECT_ROOT>\app\step4_omr\prompts\step4_read_skill.md` in full.
2. Run:
   ```powershell
   python -X utf8 -m app.agent_step4_cli prepare [--run-dir "<RUN_DIR>"] [--pages "<PAGES>"]
   ```
   Read `step4_omr/agent_tasks/manifest.json`.

### Stage 2 — Transcribe Active Windows (Strict 1-Window-at-a-Time Pipeline)
For **every** pending window in your assigned pages (**finish and `save` window N BEFORE opening window N+1 — NEVER batch-view all window images upfront and NEVER stop mid-run without saving**):
1. Read `prompt_path`, `zoom_clean_path` (**Image 1 — PRIMARY visual ground truth**), and `anchored_path` (**Image 2 — 5-color staff-line guide + Copista anchors**).
2. Transcribe ALL `measures_expected` faithfully:
   - Trust `zoom_clean_path` over Copista 4a anchors whenever they disagree.
   - **MusicXML `8va` polarity**: `8va` (sounds 1 octave HIGHER) = `"shift_type":"down"`; `8vb` (sounds 1 octave LOWER) = `"shift_type":"up"`; end hook = `"stop"` (close inside the window when the dashed hook ends, or set `exit_state.octave_shift` if it genuinely continues into the next window).
   - **Never invent unprinted time signatures**: If a bar's rhythm does not sum to the printed meter (e.g. `4/4`), recount the engraved subdivisions — NEVER fabricate a fake `5/4` or `6/4` time signature to make beats add up.
   - **Two-note alternating tremolos**: When tremolo beams bridge TWO alternating notes/chords, write BOTH at their printed full-span `type` (e.g. `"whole"` in 4/4) with `"tremolo":3,"tremolo_type":"start"` on the 1st and `"tremolo":3,"tremolo_type":"stop"` on the 2nd (compiler auto-halves duration 2:1; never split into two single-note tremolos).
   - For unpitched percussion (`is_unpitched: true`), omit `pitch`/`accidental`, use `unpitched_display` and exact `notehead`.
   - For guitar/bass TAB rhythmic slash strums with no printed fret digits, set `"notehead": "slash"` and **omit `string`/`fret`**.
   - Include active key-signature sharps/flats in written `pitch`; set `accidental` only for printed symbols.
   - On the final bar of the piece, set `"right_barline": "light-heavy"` if engraved.
3. Write **compact single-line JSON** `{"measures":[...],"exit_state":{...}}` to a unique temp file and run:
   ```powershell
   python -X utf8 -m app.agent_step4_cli save --run-dir "<RUN_DIR>" <unit_key> <window_file> <tmp_json_path>
   ```
4. **Immediate Self-Check**: Inspect `needs_fix` (and `octave_shift_check` / `tremolo_check` if present). If `needs_fix == true`, re-read `zoom_clean_path`, fix the flagged issues, and re-run `save` (max 2 retries per window). If a minor beat warning still remains after 2 retries, **NEVER abort or stop early** — keep your best transcription, move on to the next window, and report any residual bar warnings at the end.

### Stage 3 — Verify 100% Completion
Run:
```powershell
python -X utf8 -m app.agent_step4_cli status --run-dir "<RUN_DIR>"
```
Confirm `pending_windows == 0` (even if reviewed windows still carry a residual beat warning after 2 retries, complete marks-review before `compile` — inspect quality.residual after compilation and visually repair unresolved bars).

### Stage 4 — Compile, Step 5 Full-Score Synthesis & Integrity Audit
Run:
```powershell
python -X utf8 -m app.agent_step4_cli compile --run-dir "<RUN_DIR>" [--pages "<PAGES>"]
```
Report the summary metrics (`step4c.after_exact_rate`, `step5.full_score`, `integrity_audit`) and exported paths back to the user (outputs sync automatically to Tab 5 at `http://127.0.0.1:8000`).
