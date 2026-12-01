# Step 4 High-Precision OMR Cheat-Sheet (Universal Precision Profile)

Use this concise reference exclusively for `--profile precision`. Covers classical piano, orchestral full scores, vocal/choral scores, jazz big band, and rock/pop band scores (5-line + TAB + drums). Goal: **read every meaningful musical layer accurately, verify once against `mark_omission_alerts` + `echo_summary`, and output clean compact JSON**.

---

## 1. Per-Window 4-Step Loop (Never Skip Steps)

1. **Read `prompt_path` + Per-Bar Mark Radar**:
   - Check the Step 4a **Per-Bar Mark Radar** (pre-detected mid-bar clefs, accidentals, curves, dynamics/wedges, articulations, grace notes, vocal corridor ink), then inspect `zoom_clean_path` (**PRIMARY ground truth**) and `anchored_path` (5/6-color staff-line guide).
2. **Scan All 5 Layers Left-to-Right + Check Beats**:
   - Sum each voice's beats (`whole=4, half=2, quarter=1, eighth=0.5, 16th=0.25, 32nd=0.125`; dot `×1.5`; triplet `×2/3`) to match the active time signature.
3. **Write Compact Single-Line JSON & Run `save`**:
   - No pretty-printing / newlines (cuts output tokens in half). Inspect `needs_fix` and `octave_shift_check`; fix and re-save if needed (max 2 retries per window; NEVER abort on a residual beat warning).
4. **Verify `mark_omission_alerts` + `echo_summary` on `zoom_clean_path`**:
   - Re-check flagged omissions (especially naturals `♮` under high key signatures, `8va` start/stop, mid-bar clefs, slurs, wedges, pedal, lyrics, TAB digits). Patch & re-save if genuinely present on the engraving; otherwise continue to the next window.

---

## 2. 5-Layer Schema Cheat-Sheet (Omit Empty/Null Optional Keys)

- **Top-level**: `{"measures":[...],"exit_state":{"time_sig":"4/4","staves":[{"staff":1,"clef":"G2","fifths":0}],"open_slurs":[],"open_ties":[],"open_wedges":[]}}`

### Layer 1 — Structure, Barlines, Clefs, Octave Shifts
- `global_m` (must match `measures_expected`), `bar_in_system` (1-based), `time_sig` (e.g. `"4/4"`, `"2/4"`).
- `left_barline` / `right_barline`: `"repeat-start"` / `"repeat-end"` / `"light-light"` / `"light-heavy"` (final bar of piece).
- `ending`: `{"number":"1","type":"start"}` / `{"number":"1","type":"stop"}` / `{"number":"2","type":"start"}`.
- `measure_repeat`: `1` (1-bar `%`) or `2` (2-bar `//`); `multiple_rest`: integer `N`.
- **Mid-bar / opening clef or key changes (`attributes_changes`)**:
  `[{"at_event_idx":0,"staff":2,"clef":"F4"}]` (`0` = bar start; clefs: `"G2"`, `"F4"`, `"C3"`, `"C4"`, `"TAB"`, `"perc"`).
- **Octave shifts (`octave_shift`)**:
  Put in `header_directions`, `directions_before`, or `directions_after`:
  `{"type":"octave_shift","shift_type":"down","size":8,"number":1,"staff":1}`
  **CRITICAL MusicXML polarity**: `8va` (sounds 1 octave HIGHER) MUST use `"shift_type":"down"`; `8vb` (sounds 1 octave LOWER) MUST use `"shift_type":"up"`; end hook MUST use `"shift_type":"stop"`. Always transcribe the **written** staff-line pitches — the compiler shifts sounding octaves automatically.

### Layer 2 — Pitches, Accidentals/Naturals, Grace Notes, Noteheads
- `pitch`: written pitch **including active key-signature sharps/flats** (e.g. in E major with 4 sharps, uncancelled F/C/G/D are `F#`/`C#`/`G#`/`D#`).
- **High key-signature rule (≥3 sharps/flats)**: inspect the left of EVERY notehead for `# / b / ♮ / ## / bb`. When a natural `♮` is printed, strip the key-signature accidental (e.g. `"pitch":"D4","accidental":"natural"`); it stays active for that pitch & octave for the rest of the bar unless changed again.
- `accidental`: set ONLY when physically printed (`"sharp"` / `"flat"` / `"natural"` / `"double-sharp"` / `"flat-flat"`).
- `grace`: `"grace":true` (slashed acciaccatura adds `"slash":true`); **grace notes consume 0 beats**.
- `notehead`: only for non-oval heads (`"slash"` / `"x"` / `"diamond"` / `"circle-x"` / `"triangle"`).

### Layer 3 — Rhythm, Chords, Voices, Tuplets
- `kind`: `"note"` / `"rest"` / `"measure_rest"`; `staff`: `1` or `2` (grand staff / 5-line+TAB: Staff 1 uses `voice:1/2`, Staff 2 uses `voice:5/6`).
- `type`: `"whole"` / `"half"` / `"quarter"` / `"eighth"` / `"16th"` / `"32nd"` / `"64th"`; dotted adds `"dots":1` (double dot `2`).
- `chord`: simultaneous chord notes after the first note add `"chord":true`.
- `tuplet`: `{"actual":3,"normal":2,"bracket":"start"}` (omit `bracket` on middle notes, `"stop"` on last note).

### Layer 4 & 5 — Ties, Slurs, Dynamics, Wedges, Articulations, Pedal, Text
- **Ties vs Slurs**: identical adjacent pitch with no rest -> `ties:["start"]` / `["stop"]` / `["stop","start"]`; curved phrase arc across different pitches -> `slurs:[{"type":"start","number":1}]` / `[{"type":"stop","number":1}]` (keep `number` paired across barlines).
- **Articulations**: `["staccato"]` / `["accent"]` / `["tenuto"]` / `["strong-accent"]` / `["fermata"]` / `["falloff"]` / `["doit"]` / `["scoop"]`.
- **Ornaments / Arpeggio / Tremolo (CRITICAL)**: `ornaments:["trill"]` / `["mordent"]` / `["turn"]`; `arpeggiate:"up"` / `"down"` / `true`.
  - **Single-note tremolo** (slashes on ONE stem/note): `"tremolo":1|2|3` (`"tremolo_type":"single"` or omitted).
  - **Two-note alternating tremolo** (beams BETWEEN two different notes/chords): write BOTH notes/chords with their **printed full-span `type`** (e.g. `"type":"whole"` for a full 4/4 bar), `"tremolo":3,"tremolo_type":"start"` on the 1st primary note, and `"tremolo":3,"tremolo_type":"stop"` on the 2nd primary note (duration auto-halves 2:1, so two `"whole"` notes = 4 beats; NEVER split into two `"single"` tremolos!).
- **Directions** (`header_directions`, `directions_before`, `directions_after`):
  - Dynamics: `{"type":"dynamics","value":"pp","staff":1}` (`ppp/pp/p/mp/mf/f/ff/fff/fp/sfz/rfz`)
  - Wedge: `{"type":"wedge","wedge_type":"crescendo","number":1,"staff":1}` / `"diminuendo"` / `"stop"`
  - Pedal: `{"type":"pedal","pedal_type":"start","staff":2}` / `"change"` / `"stop"` (`Ped.` / `*`)
  - Tempo / Rehearsal / Words: `{"type":"metronome","beat_unit":"eighth","per_minute":144}`, `{"type":"rehearsal","text":"A"}`, `{"type":"words","text":"Très doux"}` (keep playing techniques like `pizz.`, `arco`, `con sord.`, `Dist.`, `P.M.` verbatim in `words`).

### Vocal & Band Extensions
- **Lyrics (`lyrics`)**: attach to sung noteheads `[{"number":1,"syllabic":"single","text":"come"}]` (`"begin"` / `"middle"` / `"end"` for hyphenated syllables; multiple verses use `number:1,2,3`).
- **Chord Symbols (`harmonies`)**: on top staff measures `[{"chord":"D","beat":1},{"chord":"E","beat":4.5}]`.
- **Paired 5-Line + TAB (6-string guitar / 4-string bass)**: Staff 1 (`voice:1` written pitch) + Staff 2 (`voice:5` `string` 1=top thinnest..6/4=bottom thickest, `fret` int 0..24, `pitch` sounding pitch). `save` runs math verification. Fretless rhythmic slash strums: `"notehead":"slash"` and OMIT `string`/`fret`. Dead-note X: `"notehead":"x"` + `string` (OMIT `fret`). Techniques go in `band_techniques` (`C/H.C./H/P/S/T/vib.`).
- **Drum Kit (`is_unpitched:true`)**: OMIT `pitch`/`accidental`; write `drum_piece` + `unpitched_display` + `notehead` (`kick` F4, `snare` C5, `sidestick` C5/x, `hihat_closed` G5/x, `hihat_open` G5/circle-x, `hihat_pedal` D4/x, `crash_1` A5/x, `ride_1` F5/x, `tom_high` E5, `tom_mid` D5, `tom_floor_low` A4).

---

## 3. Four Single-Line Compact JSON Templates

**Template 1: Classical Piano Grand Staff (with `8va`, mid-bar clef, natural `♮`, slur, dynamics, wedge, pedal)**
```json
{"measures":[{"global_m":4,"bar_in_system":2,"time_sig":"4/4","attributes_changes":[{"at_event_idx":2,"staff":2,"clef":"F4"}],"header_directions":[{"type":"dynamics","value":"pp","staff":1},{"type":"pedal","pedal_type":"start","staff":2}],"voices":[{"voice":1,"default_staff":1,"events":[{"kind":"note","staff":1,"pitch":"C#5","type":"quarter","slurs":[{"type":"start","number":1}],"directions_before":[{"type":"octave_shift","shift_type":"down","size":8,"number":1,"staff":1}]},{"kind":"note","staff":1,"pitch":"D5","accidental":"natural","type":"quarter","slurs":[{"type":"stop","number":1}],"directions_after":[{"type":"octave_shift","shift_type":"stop","size":8,"number":1,"staff":1}]},{"kind":"note","staff":1,"pitch":"G5","accidental":"natural","type":"half","articulations":["accent"],"directions_before":[{"type":"wedge","wedge_type":"diminuendo","number":1,"staff":1}],"directions_after":[{"type":"wedge","wedge_type":"stop","number":1,"staff":1}]}]},{"voice":5,"default_staff":2,"events":[{"kind":"note","staff":2,"pitch":"E4","type":"quarter"},{"kind":"note","staff":2,"pitch":"B4","type":"quarter"},{"kind":"note","staff":2,"pitch":"A3","type":"half"}]}]}],"exit_state":{"time_sig":"4/4","staves":[{"staff":1,"clef":"G2","fifths":4},{"staff":2,"clef":"F4","fifths":4}],"open_slurs":[],"open_ties":[],"open_wedges":[]}}
```

**Template 2: Single-Staff Vocal (with harmonies and 2-verse lyrics)**
```json
{"measures":[{"global_m":18,"bar_in_system":1,"time_sig":"4/4","harmonies":[{"chord":"D","beat":1},{"chord":"E","beat":4.5}],"voices":[{"voice":1,"default_staff":1,"events":[{"kind":"note","staff":1,"pitch":"A4","type":"half","ties":["stop"]},{"kind":"rest","staff":1,"type":"quarter"},{"kind":"note","staff":1,"pitch":"F#4","accidental":"sharp","type":"eighth","lyrics":[{"number":1,"syllabic":"single","text":"to"},{"number":2,"syllabic":"begin","text":"in"}]},{"kind":"note","staff":1,"pitch":"A4","type":"eighth","ties":["start"],"lyrics":[{"number":1,"syllabic":"single","text":"come"},{"number":2,"syllabic":"end","text":"side"}]}]}]}],"exit_state":{"time_sig":"4/4","staves":[{"staff":1,"clef":"G2","fifths":0}],"open_slurs":[],"open_ties":["A4"],"open_wedges":[]}}
```

**Template 3: Electric Guitar 5-Line + TAB Pair (with chords and fretless slash strums)**
```json
{"measures":[{"global_m":11,"bar_in_system":2,"time_sig":"4/4","voices":[{"voice":1,"default_staff":1,"events":[{"kind":"note","staff":1,"pitch":"A4","type":"quarter"},{"kind":"note","staff":1,"pitch":"D5","type":"quarter","chord":true},{"kind":"note","staff":1,"pitch":"F#5","accidental":"sharp","type":"quarter","chord":true},{"kind":"note","staff":1,"pitch":"B4","type":"eighth","notehead":"slash"},{"kind":"note","staff":1,"pitch":"B4","type":"eighth","notehead":"slash"},{"kind":"rest","staff":1,"type":"half"}]},{"voice":5,"default_staff":2,"events":[{"kind":"note","staff":2,"pitch":"A3","type":"quarter","string":4,"fret":7},{"kind":"note","staff":2,"pitch":"D4","type":"quarter","chord":true,"string":3,"fret":7},{"kind":"note","staff":2,"pitch":"F#4","type":"quarter","chord":true,"string":2,"fret":7},{"kind":"note","staff":2,"pitch":"B4","type":"eighth","notehead":"slash"},{"kind":"note","staff":2,"pitch":"B4","type":"eighth","notehead":"slash"},{"kind":"rest","staff":2,"type":"half"}]}]}],"exit_state":{"time_sig":"4/4","staves":[{"staff":1,"clef":"G2","fifths":0},{"staff":2,"clef":"TAB","fifths":0}],"open_slurs":[],"open_ties":[],"open_wedges":[]}}
```

**Template 4: 5-Line Drum Kit (Two Voices)**
```json
{"measures":[{"global_m":1,"bar_in_system":1,"time_sig":"4/4","voices":[{"voice":1,"default_staff":1,"events":[{"kind":"note","staff":1,"drum_piece":"hihat_closed","unpitched_display":"G5","notehead":"x","type":"eighth"},{"kind":"note","staff":1,"drum_piece":"hihat_closed","unpitched_display":"G5","notehead":"x","type":"eighth"},{"kind":"note","staff":1,"drum_piece":"snare","unpitched_display":"C5","type":"quarter"},{"kind":"note","staff":1,"drum_piece":"hihat_closed","unpitched_display":"G5","notehead":"x","type":"quarter"},{"kind":"note","staff":1,"drum_piece":"snare","unpitched_display":"C5","type":"quarter"}]},{"voice":2,"default_staff":1,"events":[{"kind":"note","staff":1,"drum_piece":"kick","unpitched_display":"F4","type":"half"},{"kind":"note","staff":1,"drum_piece":"kick","unpitched_display":"F4","type":"half"}]}]}],"exit_state":{"time_sig":"4/4","staves":[{"staff":1,"clef":"perc","fifths":0}],"open_slurs":[],"open_ties":[],"open_wedges":[]}}
```
