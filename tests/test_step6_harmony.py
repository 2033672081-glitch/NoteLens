"""Unit & FastAPI integration tests for Step 6 Interactive Harmony Analysis."""
from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from app.step6_harmony.nct_weighter import (
    build_concert_pianoroll,
    detect_pedal_bars,
    extract_score_meta,
    extract_weighted_notes,
)
from app.step6_harmony.pipeline import (
    analyze_musicxml_harmony,
    apply_key_edit,
    get_step6_store_dir,
    regranulate_analysis,
)
from app.step6_harmony.selective_audit import (
    apply_audit_patches,
    build_blind_context_dossier,
    detect_suspicious_spans,
    parse_llm_patch_json,
)
from app.step6_harmony.theory_postprocess import (
    apply_key_aware_theory_rules,
    classify_tsd_function,
    respell_chord_symbols_from_xml,
)


def _make_cadence_musicxml() -> str:
    """4-bar C major chorale cadence: I (C) -> IV (F) -> V7 (G7) -> I (C), with a repeated neighbor tone."""
    return """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <work><work-title>Test Cadence</work-title></work>
  <part-list>
    <score-part id="P1"><part-name>Soprano</part-name></score-part>
    <score-part id="P2"><part-name>Alto</part-name></score-part>
    <score-part id="P3"><part-name>Bass</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths><mode>major</mode></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
      </attributes>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><type>eighth</type></note>
      <note><pitch><step>F</step><alter>1</alter><octave>4</octave></pitch><duration>1</duration><voice>1</voice><type>16th</type></note>
      <note><pitch><step>F</step><alter>1</alter><octave>4</octave></pitch><duration>1</duration><voice>1</voice><type>16th</type></note>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>12</duration><voice>1</voice><type>half</type></note>
    </measure>
    <measure number="2">
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
    </measure>
    <measure number="3">
      <note><pitch><step>B</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>
      <note><pitch><step>F</step><octave>5</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>
    </measure>
    <measure number="4">
      <note><pitch><step>E</step><octave>5</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
    </measure>
  </part>
  <part id="P2">
    <measure number="1">
      <attributes><divisions>2</divisions></attributes>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>whole</type></note>
    </measure>
    <measure number="2">
      <note><pitch><step>F</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>whole</type></note>
    </measure>
    <measure number="3">
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>whole</type></note>
    </measure>
    <measure number="4">
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>whole</type></note>
    </measure>
  </part>
  <part id="P3">
    <measure number="1">
      <attributes><divisions>2</divisions></attributes>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>8</duration><voice>1</voice><type>whole</type></note>
    </measure>
    <measure number="2">
      <note><pitch><step>F</step><octave>3</octave></pitch><duration>8</duration><voice>1</voice><type>whole</type></note>
    </measure>
    <measure number="3">
      <note><pitch><step>G</step><octave>2</octave></pitch><duration>8</duration><voice>1</voice><type>whole</type></note>
    </measure>
    <measure number="4">
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>8</duration><voice>1</voice><type>whole</type></note>
    </measure>
  </part>
</score-partwise>
"""


def _make_pedal_and_transpose_musicxml() -> str:
    """4-bar score with a sustained D2 bass pedal across bars 1-4 and a Bb Clarinet written C5 (-> concert Bb4)."""
    return """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list>
    <score-part id="P1"><part-name>Clarinet in Bb</part-name></score-part>
    <score-part id="P2"><part-name>Cello</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <transpose><diatonic>-1</diatonic><chromatic>-2</chromatic></transpose>
      </attributes>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice></note>
    </measure>
    <measure number="2"><note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice></note></measure>
    <measure number="3"><note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice></note></measure>
    <measure number="4"><note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice></note></measure>
  </part>
  <part id="P2">
    <measure number="1">
      <attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <note><pitch><step>D</step><octave>2</octave></pitch><duration>4</duration><voice>1</voice></note>
    </measure>
    <measure number="2"><note><pitch><step>D</step><octave>2</octave></pitch><duration>4</duration><voice>1</voice></note></measure>
    <measure number="3"><note><pitch><step>D</step><octave>2</octave></pitch><duration>4</duration><voice>1</voice></note></measure>
    <measure number="4"><note><pitch><step>D</step><octave>2</octave></pitch><duration>4</duration><voice>1</voice></note></measure>
  </part>
</score-partwise>
"""


class TestStep6Harmony(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix="notelens_step6_test_"))
        self.cadence_xml = self._tmp / "cadence.musicxml"
        self.cadence_xml.write_text(_make_cadence_musicxml(), encoding="utf-8")
        self.pedal_xml = self._tmp / "pedal_transpose.musicxml"
        self.pedal_xml.write_text(_make_pedal_and_transpose_musicxml(), encoding="utf-8")
        self._created_analysis_ids: list[str] = []

    def tearDown(self) -> None:
        shutil.rmtree(self._tmp, ignore_errors=True)
        store = get_step6_store_dir()
        for aid in self._created_analysis_ids:
            shutil.rmtree(store / aid, ignore_errors=True)

    def test_nct_same_pitch_run_collapsing_and_meta(self) -> None:
        meta = extract_score_meta(self.cadence_xml)
        self.assertEqual(meta["title"], "Test Cadence")
        self.assertEqual(meta["parts_count"], 3)
        self.assertEqual(meta["measures_count"], 4)
        self.assertAlmostEqual(meta["total_qb"], 16.0, places=2)

        w_notes, barlines = extract_weighted_notes(self.cadence_xml)
        self.assertEqual(len(barlines), 4)
        f_sharps = [n for n in w_notes if n.pc == 6]
        self.assertEqual(len(f_sharps), 2)
        for n in f_sharps:
            self.assertEqual(n.nct_tag, "NT")
            self.assertLess(n.weight, 0.5)

    def test_concert_transposition_and_pedal_detection(self) -> None:
        w_notes, barlines = extract_weighted_notes(self.pedal_xml)
        # Written C5 with chromatic=-2 must resolve to concert Bb4 (MIDI 70, pc 10)
        clar_notes = [n for n in w_notes if n.part_id == "P1"]
        self.assertTrue(clar_notes)
        self.assertTrue(all(n.midi == 70 and n.pc == 10 for n in clar_notes))

        pedals = detect_pedal_bars(w_notes, barlines)
        self.assertGreaterEqual(len(pedals), 3)
        self.assertTrue(all(pc == 2 for pc in pedals.values()))

        pr, total_qb = build_concert_pianoroll(self.pedal_xml, resolution=4)
        self.assertIsNotNone(pr)
        self.assertEqual(pr.shape[0], 88)
        self.assertAlmostEqual(total_qb, 16.0, places=2)
        # Concert Bb4 = MIDI 70 -> row 70 - 21 = 49
        self.assertGreater(float(pr[70 - 21].sum()), 0.0)
        # Concert D2 = MIDI 38 -> row 38 - 21 = 17
        self.assertGreater(float(pr[38 - 21].sum()), 0.0)

    def test_tsd_classification_and_classical_vs_pop_gating(self) -> None:
        self.assertEqual(classify_tsd_function("viio65")["label"], "DVII")
        self.assertEqual(classify_tsd_function("Cad64")["label"], "K64")
        self.assertEqual(classify_tsd_function("V7/V")["group"], "DD")
        self.assertEqual(classify_tsd_function("ii65")["label"], "SII")
        self.assertEqual(classify_tsd_function("I")["label"], "T")

        sample_events = [
            {
                "onset_qb": 0.0, "offset_qb": 4.0,
                "root_pc": 0, "quality": "M", "bass_pc": 0, "inversion": 0,
                "chord_symbol": "C", "local_key": "C major", "key_pc": 0, "key_mode": "major",
                "roman": "I", "degree": "1",
            },
            {
                "onset_qb": 4.0, "offset_qb": 8.0,
                "root_pc": 5, "quality": "M", "bass_pc": 5, "inversion": 0,
                "chord_symbol": "F", "local_key": "C major", "key_pc": 0, "key_mode": "major",
                "roman": "IV", "degree": "4",
            },
            {
                "onset_qb": 8.0, "offset_qb": 12.0,
                "root_pc": 7, "quality": "D7", "bass_pc": 7, "inversion": 0,
                "chord_symbol": "G7", "local_key": "C major", "key_pc": 0, "key_mode": "major",
                "roman": "V7", "degree": "5",
            },
            {
                "onset_qb": 12.0, "offset_qb": 16.0,
                "root_pc": 0, "quality": "M", "bass_pc": 0, "inversion": 0,
                "chord_symbol": "C", "local_key": "C major", "key_pc": 0, "key_mode": "major",
                "roman": "I", "degree": "1",
            },
        ]

        pop_ev, _, pop_stats = apply_key_aware_theory_rules(
            sample_events, self.cadence_xml, style="pop", viterbi_granularity="standard"
        )
        self.assertEqual(pop_stats["cad64_recovered"], 0)
        self.assertEqual(pop_stats["v7_viio_disambig"], 0)
        self.assertTrue(len(pop_ev) >= 1)

        cls_ev, _, cls_stats = apply_key_aware_theory_rules(
            sample_events, self.cadence_xml, style="classical", viterbi_granularity="standard"
        )
        self.assertIn("cad64_recovered", cls_stats)
        spelled = respell_chord_symbols_from_xml(cls_ev, self.cadence_xml)
        self.assertEqual(spelled[0]["chord_symbol"], "C")

    def test_selective_audit_patch_parsing_and_splits(self) -> None:
        raw_md = '```json\n{"patches": [{"ev_idx": 0, "root": "G", "quality": "D7", "bass": "D", "roman": "V43", "reason": "test"}]}\n```'
        patches = parse_llm_patch_json(raw_md)
        self.assertEqual(len(patches), 1)
        self.assertEqual(patches[0]["roman"], "V43")

        events = [
            {
                "onset_qb": 0.0, "offset_qb": 4.0,
                "root_pc": 0, "quality": "M", "bass_pc": 0, "inversion": 0,
                "chord_symbol": "C", "local_key": "C major", "key_pc": 0, "key_mode": "major",
                "roman": "I", "degree": "1",
            },
            {
                "onset_qb": 4.0, "offset_qb": 8.0,
                "root_pc": 5, "quality": "M", "bass_pc": 5, "inversion": 0,
                "chord_symbol": "F", "local_key": "C major", "key_pc": 0, "key_mode": "major",
                "roman": "IV", "degree": "4",
            },
        ]
        patched = apply_audit_patches(
            events,
            [
                {"ev_idx": 0, "root": "G", "quality": "D7", "bass": "D", "roman": "V43", "reason": "fix"},
                {
                    "ev_idx": 1,
                    "splits": [
                        {"onset_qb": 4.0, "offset_qb": 6.0, "root": "D", "quality": "m", "bass": "F", "roman": "ii6"},
                        {"onset_qb": 6.0, "offset_qb": 8.0, "root": "G", "quality": "D7", "bass": "G", "roman": "V7"},
                    ],
                },
            ],
            self.cadence_xml,
        )
        self.assertEqual(len(patched), 3)
        self.assertEqual(patched[0]["roman"], "V43")
        self.assertTrue(patched[0]["audited"])
        self.assertEqual(patched[1]["roman"], "ii6")
        self.assertEqual(patched[2]["roman"], "V7")

        # Dossier generation sanity check
        flagged = detect_suspicious_spans(patched, self.cadence_xml)
        if flagged:
            dossier = build_blind_context_dossier(patched, self.cadence_xml, flagged, ctx_bars=2)
            self.assertIn("CASE #", dossier)

    def test_pipeline_fallback_regranulate_and_edit_key(self) -> None:
        res = analyze_musicxml_harmony(
            self.cadence_xml,
            style="classical",
            granularity="standard",
            force_fallback=True,
            source_label="cadence.musicxml",
        )
        self.assertEqual(res["engine_used"], "template_fallback")
        self.assertEqual(res["score_meta"]["measures_count"], 4)
        self.assertGreaterEqual(len(res["events"]), 1)
        self.assertTrue(all("tsd" in e and "measure_index" in e for e in res["events"]))

        # Re-granulate to compact without re-running chord extractor
        res_c = regranulate_analysis(res, self.cadence_xml, "compact")
        self.assertEqual(res_c["granularity"], "compact")
        self.assertLessEqual(len(res_c["events"]), len(res["events"]) + 1)

        # Edit key segment to G major and verify re-resolution
        res_k = apply_key_edit(res, self.cadence_xml, seg_index=0, key_tonic="G", key_mode="major")
        self.assertEqual(res_k["key_segments"][0]["local_key"], "G major")
        self.assertEqual(res_k["events"][0]["local_key"], "G major")

    def test_fastapi_step6_endpoints(self) -> None:
        from fastapi.testclient import TestClient
        from app.server import app

        client = TestClient(app)

        # 1. Index page mounts Step 6 tab & script
        r_idx = client.get("/")
        self.assertEqual(r_idx.status_code, 200)
        self.assertIn("tabHarmony", r_idx.text)
        self.assertIn("/static/js/step6_harmony.js", r_idx.text)

        # 2. Status endpoint
        r_st = client.get("/api/step6/harmony/status")
        self.assertEqual(r_st.status_code, 200)
        st_data = r_st.json()
        self.assertTrue(st_data["ok"])
        self.assertIn("examples", st_data)

        # 3. Upload & analyze
        r_up = client.post(
            "/api/step6/harmony/upload_analyze",
            files={"file": ("cadence.musicxml", self.cadence_xml.read_bytes(), "application/xml")},
            data={"style": "classical", "granularity": "standard", "key_granularity": "macro"},
        )
        self.assertEqual(r_up.status_code, 200)
        up_data = r_up.json()
        self.assertTrue(up_data["ok"])
        aid = up_data["analysis"]["analysis_id"]
        self._created_analysis_ids.append(aid)

        # 4. Get analysis & XML copy
        r_get = client.get(f"/api/step6/harmony/{aid}")
        self.assertEqual(r_get.status_code, 200)
        self.assertTrue(r_get.json()["ok"])

        r_xml = client.get(f"/api/step6/harmony/{aid}/xml")
        self.assertEqual(r_xml.status_code, 200)
        self.assertIn("<score-partwise", r_xml.text)

        # 5. Re-granulate
        r_gr = client.post(f"/api/step6/harmony/{aid}/regranulate", json={"granularity": "compact"})
        self.assertEqual(r_gr.status_code, 200)
        self.assertEqual(r_gr.json()["analysis"]["granularity"], "compact")

        # 6. Edit key
        r_ek = client.post(
            f"/api/step6/harmony/{aid}/edit_key",
            json={"seg_index": 0, "key_tonic": "A", "key_mode": "minor"},
        )
        self.assertEqual(r_ek.status_code, 200)
        self.assertEqual(r_ek.json()["analysis"]["key_segments"][0]["local_key"], "A minor")

        # 7. Edit chord
        r_ec = client.post(
            f"/api/step6/harmony/{aid}/edit_chord",
            json={"ev_idx": 0, "root": "E", "quality": "D7", "bass": "G#", "roman": "V65"},
        )
        self.assertEqual(r_ec.status_code, 200)
        ev0 = r_ec.json()["analysis"]["events"][0]
        self.assertEqual(ev0["roman"], "V65")
        self.assertTrue(ev0["audited"])

        # 8. External Agent unified Two-Stage Sequential Global Critic workflow (Classical & Modern)
        r_ag = client.post(f"/api/step6/harmony/{aid}/audit", json={"mode": "agent"})
        self.assertEqual(r_ag.status_code, 200)
        ag_data = r_ag.json()
        self.assertTrue(ag_data["ok"])
        self.assertEqual(ag_data["mode"], "agent_dossier")
        self.assertIn("handoff_task.md", ag_data["handoff_prompt"])
        self.assertLess(len(ag_data["handoff_prompt"]), 500)
        task_md_fp = Path(ag_data["handoff_task_path"])
        self.assertTrue(task_md_fp.is_file())
        task_md_txt = task_md_fp.read_text(encoding="utf-8")
        self.assertIn("agent_cli build-critic-packet", task_md_txt)
        self.assertIn("agent_cli set-critic-events", task_md_txt)
        self.assertIn("agent_cli set-commentary", task_md_txt)
        self.assertGreaterEqual(int(ag_data.get("modern_slices_count") or 0), 1)
        self.assertTrue(Path(ag_data["modulation_summary_path"]).is_file())
        self.assertTrue(Path(ag_data["dossier_path"]).is_file())

        from app.step6_harmony.agent_cli import apply_keys_file_to_analysis, apply_patch_file_to_analysis

        keys_file = self._tmp / "agent_keys.json"
        keys_file.write_text(
            '{"key_segments": ['
            '{"start_measure": 1, "end_measure": 2, "key_tonic": "C", "key_mode": "major"}, '
            '{"start_measure": 3, "end_measure": 4, "key_tonic": "G", "key_mode": "major"}'
            ']}',
            encoding="utf-8",
        )
        k_res = apply_keys_file_to_analysis(aid, keys_file)
        self.assertEqual(k_res["key_segments_count"], 2)
        self.assertTrue(Path(k_res["dossier_path"]).is_file())

        r_sync1 = client.get(f"/api/step6/harmony/{aid}")
        segs1 = r_sync1.json()["analysis"]["key_segments"]
        self.assertEqual(len(segs1), 2)
        self.assertEqual(segs1[0]["local_key"], "C major")
        self.assertEqual(segs1[1]["local_key"], "G major")

        patch_file = self._tmp / "agent_patch.json"
        patch_file.write_text(
            '{"patches": [{"ev_idx": 0, "root": "C", "quality": "M", "bass": "C", "roman": "I", "reason": "agent"}]}',
            encoding="utf-8",
        )
        cli_res = apply_patch_file_to_analysis(aid, patch_file)
        self.assertEqual(cli_res["chord_patches_applied"], 1)
        r_sync2 = client.get(f"/api/step6/harmony/{aid}")
        self.assertEqual(r_sync2.json()["analysis"]["events"][0]["roman"], "I")

        # 9. Apply pasted JSON patch via web endpoint
        r_ap = client.post(
            f"/api/step6/harmony/{aid}/apply_audit",
            json={"patches": '{"patches": [{"ev_idx": 0, "root": "A", "quality": "m", "bass": "A", "roman": "v"}]}'},
        )
        self.assertEqual(r_ap.status_code, 200)
        self.assertEqual(r_ap.json()["applied_count"], 1)
        self.assertEqual(r_ap.json()["analysis"]["events"][0]["roman"], "v")

        # 10. Instant restyle to modern extended harmony & direct modern chord_symbol edit
        r_mod = client.post(f"/api/step6/harmony/{aid}/restyle", json={"style": "modern"})
        self.assertEqual(r_mod.status_code, 200)
        self.assertEqual(r_mod.json()["analysis"]["style"], "modern")

        r_ec_mod = client.post(
            f"/api/step6/harmony/{aid}/edit_chord",
            json={"ev_idx": 0, "root": "E", "quality": "M7", "bass": "E", "chord_symbol": "Emaj9(#11)"},
        )
        self.assertEqual(r_ec_mod.status_code, 200)
        self.assertEqual(r_ec_mod.json()["analysis"]["events"][0]["chord_symbol"], "Emaj9(#11)")

        # Modern external Agent prompt uses explicit non-abbreviated modern instructions
        r_ag_mod = client.post(f"/api/step6/harmony/{aid}/audit", json={"mode": "agent"})
        self.assertEqual(r_ag_mod.status_code, 200)
        self.assertIn("Emaj9", r_ag_mod.json()["system_prompt"])

        # 11. Export JSON
        r_ex = client.get(f"/api/step6/harmony/{aid}/export_json")
        self.assertEqual(r_ex.status_code, 200)
        self.assertIn("analysis_id", r_ex.text)

    def test_modern_extended_chords_no_abbreviations(self) -> None:
        from app.step6_harmony.modern_harmony import _build_modern_symbol_and_degree

        # Emaj9(#11): E(4), G#(8), B(11), D#(3), F#(6), A#(10)
        sym, fam, _ = _build_modern_symbol_and_degree(
            4, "M", {4: 2.0, 8: 1.5, 11: 1.5, 3: 1.2, 6: 1.0, 10: 0.9}, 4,
            {4: "E", 8: "G#", 11: "B", 3: "D#", 6: "F#", 10: "A#"}, 4, "major",
        )
        self.assertEqual(sym, "Emaj9(#11)")
        self.assertEqual(fam, "maj7")

        # C#m11: C#(1), E(4), G#(8), B(11), F#(6)
        sym2, _, _ = _build_modern_symbol_and_degree(
            1, "m", {1: 2.0, 4: 1.5, 8: 1.5, 11: 1.2, 6: 1.0}, 1,
            {1: "C#", 4: "E", 8: "G#", 11: "B", 6: "F#"}, 4, "major",
        )
        self.assertEqual(sym2, "C#m11")

        # F#9sus4: F#(6), B(11), C#(1), E(4), G#(8) — no A#(10) 3rd
        sym3, _, _ = _build_modern_symbol_and_degree(
            6, "D7", {6: 2.0, 11: 1.5, 1: 1.5, 4: 1.2, 8: 1.0}, 6,
            {6: "F#", 11: "B", 1: "C#", 4: "E", 8: "G#"}, 4, "major",
        )
        self.assertEqual(sym3, "F#9sus4")

        # D#m7(b5)/A: no ø7 shorthand!
        sym4, _, _ = _build_modern_symbol_and_degree(
            3, "hdim7", {3: 2.0, 6: 1.5, 9: 1.5, 1: 1.2}, 9,
            {3: "D#", 6: "F#", 9: "A", 1: "C#"}, 4, "major",
        )
        self.assertEqual(sym4, "D#m7(b5)/A")

    def test_canonical_harmony_format_normalization(self) -> None:
        from app.step6_harmony.schema import (
            CANONICAL_QUALITIES,
            normalize_chord_symbol,
            normalize_harmony_event,
            normalize_quality,
            normalize_roman,
        )

        # Symbol canonicalization
        self.assertEqual(normalize_chord_symbol("A-/C"), "Am/C")
        self.assertEqual(normalize_chord_symbol("FΔ7"), "Fmaj7")
        self.assertEqual(normalize_chord_symbol("BbΔ9"), "Bbmaj9")
        self.assertEqual(normalize_chord_symbol("F#m7b5"), "F#m7(b5)")
        self.assertEqual(normalize_chord_symbol("Fø9"), "Fm9(b5)")
        self.assertEqual(normalize_chord_symbol("C°7"), "Cdim7")
        self.assertEqual(normalize_chord_symbol("Eb+"), "Ebaug")
        self.assertEqual(normalize_chord_symbol("D-/C◇"), "Dm/C")
        self.assertEqual(normalize_chord_symbol("D◇7_4"), "D7sus4")
        self.assertEqual(normalize_chord_symbol("C◇7/G"), "C7(no3)/G")
        self.assertEqual(normalize_chord_symbol("F# major pentatonic"), "F# major pentatonic")

        # Roman canonicalization
        self.assertEqual(normalize_roman("iii6/5"), "iii65")
        self.assertEqual(normalize_roman("Imaj7—8"), "Imaj7")
        self.assertEqual(normalize_roman("IVΔ9"), "IVmaj9")
        self.assertEqual(normalize_roman("K64"), "Cad64")
        self.assertEqual(normalize_roman("V7/ii"), "V7/ii")
        self.assertEqual(normalize_roman("vi/V◇"), "vi/V")

        # Quality enum canonicalization (case-sensitive M vs m, M7 vs m7)
        self.assertEqual(normalize_quality("M"), "")
        self.assertEqual(normalize_quality("M7"), "maj7")
        self.assertEqual(normalize_quality("m7"), "m7")
        self.assertEqual(normalize_quality("D7"), "7")
        self.assertEqual(normalize_quality("hdim7"), "m7b5")
        self.assertEqual(normalize_quality("min"), "m")

        # Full event normalization
        ev = normalize_harmony_event({
            "chord_symbol": "A-7/C",
            "roman": "iii6/5",
            "quality": "min",
        })
        self.assertEqual(ev["chord_symbol"], "Am7/C")
        self.assertEqual(ev["roman"], "iii65")
        self.assertIn(ev["quality"], CANONICAL_QUALITIES)
        self.assertEqual(ev["quality"], "m7")
        self.assertEqual(ev["root_pc"], 9)
        self.assertEqual(ev["bass_pc"], 0)
        self.assertEqual(ev["inversion"], 1)

    def test_counterpoint_salience_and_consensus(self) -> None:
        from app.step6_harmony.counterpoint_salience import (
            acoustic_fit_score,
            analyze_score_salience_bundle,
            merge_multiview_consensus,
        )

        bundle = analyze_score_salience_bundle(self.cadence_xml, modern_mode=False)
        self.assertEqual(bundle["total_measures"], 4)
        self.assertIn(1, bundle["beats"])
        self.assertGreater(len(bundle["beats"][1]), 0)
        self.assertGreater(len(bundle["beats"][1][0]["cands"]), 0)

        # Concert transposition check: Clarinet in Bb (written C5, transpose -2) must sound as Bb (pc 10)
        pedal_bundle = analyze_score_salience_bundle(self.pedal_xml, modern_mode=False)
        top_pcs_m1 = " ".join(pedal_bundle["beats"][1][0]["top_pcs"])
        self.assertIn("Bb:", top_pcs_m1)

        # Missing-tone-aware fit_score penalizes bloated chords with absent notes
        be = {"top_pcs": ["C:40", "Eb:35", "Gb:25"], "bass": "C2", "nov": 0.4, "cands": ["Cdim(90%)"]}
        self.assertGreater(acoustic_fit_score("Cdim", be), acoustic_fit_score("D7(b9)/C", be))

        # Deterministic 3-view consensus prunes singleton extras and honors 2-of-3 majority
        runs = {
            "a": [{"measure": 1, "beat": 1.0, "symbol": "C"}, {"measure": 1, "beat": 4.0, "symbol": "Am"}],
            "b": [{"measure": 1, "beat": 1.0, "symbol": "C"}],
            "c": [{"measure": 1, "beat": 1.0, "symbol": "C"}],
        }
        merged = merge_multiview_consensus(runs, bundle)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["symbol"], "C")

    def test_two_stage_sequential_critic_and_dynamics_invariance(self) -> None:
        import json
        from app.step6_harmony.agent_cli import (
            apply_critic_events_to_analysis,
            build_step6_agent_handoff_prompt,
            write_audit_dossier_file,
            write_modern_full_score_slices,
            write_modulation_summary_file,
        )
        from app.step6_harmony.counterpoint_salience import (
            analyze_score_salience_bundle,
            build_sequential_critic_packet,
        )
        from app.step6_harmony.pipeline import analyze_musicxml_harmony, load_analysis, save_analysis

        # 1. Verify acoustic salience completely ignores dynamic markings (<dynamics> pp/ff/sf)
        raw_xml = self.cadence_xml.read_text(encoding="utf-8")
        dyn_xml = self._tmp / "cadence_with_dynamics.musicxml"
        dyn_xml.write_text(
            raw_xml.replace(
                "<measure number=\"1\">",
                "<measure number=\"1\"><direction><direction-type><dynamics><pp/></dynamics></direction-type></direction>",
                1,
            ).replace(
                "<measure number=\"3\">",
                "<measure number=\"3\"><direction><direction-type><dynamics><ff/></dynamics></direction-type></direction>",
                1,
            ),
            encoding="utf-8",
        )
        b_plain = analyze_score_salience_bundle(self.cadence_xml, modern_mode=False)
        b_dyn = analyze_score_salience_bundle(dyn_xml, modern_mode=False)
        self.assertEqual(b_plain["beats"], b_dyn["beats"])

        # 2. End-to-end Stage 1 -> Stage 2 Sequential Critic (Half-1 -> Half-2) -> set-critic-events
        res = analyze_musicxml_harmony(
            self.cadence_xml,
            source_label="cadence_critic",
            style="classical",
            force_fallback=True,
        )
        aid = res["analysis_id"]
        save_analysis(res)
        try:
            mod_p, _ = write_modulation_summary_file(res)
            dos_p, _ = write_audit_dossier_file(res)
            rules_p, slices = write_modern_full_score_slices(res, chunk_bars=4)
            sdir = rules_p.parent

            # Check compact handoff launcher + full handoff_task.md in both Classical and Modern styles
            prompt_cls = build_step6_agent_handoff_prompt(res, mod_p, dos_p, modern_rules_path=rules_p, modern_slices=slices)
            self.assertIn("handoff_task.md", prompt_cls)
            self.assertLess(len(prompt_cls), 500)
            task_cls = (dos_p.parent / "handoff_task.md").read_text(encoding="utf-8")
            self.assertIn("build-critic-packet", task_cls)
            self.assertIn("--half 1", task_cls)
            self.assertIn("--half 2", task_cls)
            self.assertIn("set-critic-events", task_cls)
            self.assertIn("merge-consensus", task_cls)

            res_mod = dict(res, style="modern")
            prompt_mod = build_step6_agent_handoff_prompt(res_mod, mod_p, dos_p, modern_rules_path=rules_p, modern_slices=slices)
            self.assertIn("handoff_task.md", prompt_mod)
            task_mod = (dos_p.parent / "handoff_task.md").read_text(encoding="utf-8")
            self.assertIn("build-critic-packet", task_mod)
            self.assertIn("set-critic-events", task_mod)

            # Write mock Stage-1 slice output and build Half-1 critic packet
            (sdir / "slice_01_out.json").write_text(
                json.dumps({
                    "events": [
                        {"measure": 1, "beat": 1.0, "local_key": "C major", "symbol": "C", "roman": "I"},
                        {"measure": 2, "beat": 1.0, "local_key": "C major", "symbol": "F", "roman": "IV"},
                        {"measure": 3, "beat": 1.0, "local_key": "G major", "symbol": "D7", "roman": "V7"},
                        {"measure": 4, "beat": 1.0, "local_key": "G major", "symbol": "G", "roman": "I"},
                    ]
                }, ensure_ascii=False),
                encoding="utf-8",
            )
            h1_info = build_sequential_critic_packet(sdir, half=1, style="classical", bachi_events=res.get("events"))
            self.assertEqual((h1_info["start_measure"], h1_info["end_measure"]), (1, 2))
            self.assertTrue(Path(h1_info["packet_path"]).is_file())
            self.assertIn("[STAGE1_DRAFT]", Path(h1_info["packet_path"]).read_text(encoding="utf-8"))

            # Write Half-1 finalized critic output + fake parallel_map mapping m.1->m.3 to verify [HALF1_PARALLEL_FINAL]
            (sdir / "critic_h1_out.json").write_text(
                json.dumps({
                    "events": [
                        {"measure": 1, "beat": 1.0, "local_key": "C major", "symbol": "C", "roman": "I"},
                        {"measure": 2, "beat": 1.0, "local_key": "C major", "symbol": "F", "roman": "IV"},
                    ]
                }, ensure_ascii=False),
                encoding="utf-8",
            )
            (sdir / "parallel_map.json").write_text(
                json.dumps({"parallel_spans": [{"src": [1, 2], "dst": [3, 4], "len": 2, "sim": 0.96}], "sequence_spans": []}),
                encoding="utf-8",
            )
            h2_info = build_sequential_critic_packet(sdir, half=2, style="classical", bachi_events=res.get("events"))
            self.assertEqual((h2_info["start_measure"], h2_info["end_measure"]), (3, 4))
            self.assertEqual(h2_info["half1_loaded"], 2)
            h2_txt = Path(h2_info["packet_path"]).read_text(encoding="utf-8")
            self.assertIn("[HALF1_PARALLEL_FINAL] m.1=>[b1:C(I)]", h2_txt)

            # Write Half-2 finalized critic output and ingest via set-critic-events
            (sdir / "critic_h2_out.json").write_text(
                json.dumps({
                    "events": [
                        {"measure": 3, "beat": 1.0, "local_key": "G major", "symbol": "D7", "roman": "V7"},
                        {"measure": 4, "beat": 1.0, "local_key": "G major", "symbol": "G", "roman": "I"},
                    ]
                }, ensure_ascii=False),
                encoding="utf-8",
            )
            ing = apply_critic_events_to_analysis(aid, sdir)
            self.assertEqual(ing["style"], "classical")
            self.assertEqual(ing["total_events"], 4)
            self.assertEqual(ing["key_segments"], 2)
            saved = load_analysis(aid)
            self.assertIsNotNone(saved)
            self.assertEqual(saved["style"], "classical")
            self.assertEqual(len(saved["key_segments"]), 2)
            self.assertEqual(saved["key_segments"][0]["local_key"], "C major")
            self.assertEqual(saved["key_segments"][1]["local_key"], "G major")
            self.assertEqual(saved["events"][1]["tsd"]["group"], "S")
            self.assertEqual(saved["events"][2]["tsd"]["group"], "D")
            self.assertEqual(len(saved["raw_events"]), 4)
            self.assertEqual(len(saved["pp_events"]), 4)
        finally:
            shutil.rmtree(get_step6_store_dir() / aid, ignore_errors=True)

    def test_live_sync_watch_incremental_slices_critic_commentary(self) -> None:
        import json
        import os
        import time
        from fastapi.testclient import TestClient
        from app.server import app
        from app.step6_harmony.agent_cli import write_modern_full_score_slices
        from app.step6_harmony.pipeline import analyze_musicxml_harmony, save_analysis

        client = TestClient(app)
        res = analyze_musicxml_harmony(
            self.cadence_xml,
            source_label="cadence_live_watch",
            style="classical",
            force_fallback=True,
        )
        aid = res["analysis_id"]
        save_analysis(res)
        try:
            rules_p, _ = write_modern_full_score_slices(res, chunk_bars=2)
            sdir = rules_p.parent
            store_dir = get_step6_store_dir() / aid

            # 1. Baseline poll with since_mtime=0 returns changed=False and current mtime
            w0 = client.get(f"/api/step6/harmony/{aid}/watch", params={"since_mtime": 0})
            self.assertEqual(w0.status_code, 200)
            d0 = w0.json()
            self.assertTrue(d0["ok"])
            self.assertFalse(d0["changed"])
            mt = float(d0["mtime"])
            self.assertGreater(mt, 0.0)

            # 2. Agent writes slice_01_out.json (m.1-2) -> /watch merges live!
            s1_fp = sdir / "slice_01_out.json"
            s1_fp.write_text(
                json.dumps({
                    "events": [
                        {"measure": 1, "beat": 1.0, "local_key": "C major", "symbol": "C", "roman": "I"},
                        {"measure": 2, "beat": 1.0, "local_key": "C major", "symbol": "F", "roman": "IV"},
                    ]
                }),
                encoding="utf-8",
            )
            os.utime(s1_fp, (mt + 2.0, mt + 2.0))
            w1 = client.get(f"/api/step6/harmony/{aid}/watch", params={"since_mtime": mt})
            d1 = w1.json()
            self.assertTrue(d1["ok"])
            self.assertTrue(d1["changed"])
            self.assertEqual(d1["analysis"]["events"][0]["chord_symbol"], "C")
            self.assertEqual(d1["analysis"]["events"][1]["chord_symbol"], "F")
            self.assertIn("阶段一实时同步", d1["live_status"])
            mt = float(d1["mtime"])

            # 3. Half-written invalid JSON in slice_02_out.json is safely skipped without error
            s2_fp = sdir / "slice_02_out.json"
            s2_fp.write_text('{"events": [{"measure": 3,', encoding="utf-8")
            os.utime(s2_fp, (mt + 2.0, mt + 2.0))
            w_bad = client.get(f"/api/step6/harmony/{aid}/watch", params={"since_mtime": mt})
            self.assertEqual(w_bad.status_code, 200)
            self.assertFalse(w_bad.json()["changed"])

            # 4. Once slice_02_out.json finishes writing, /watch merges m.3-4 cleanly
            s2_fp.write_text(
                json.dumps({
                    "events": [
                        {"measure": 3, "beat": 1.0, "local_key": "C major", "symbol": "G7", "roman": "V7"},
                        {"measure": 4, "beat": 1.0, "local_key": "C major", "symbol": "C", "roman": "I"},
                    ]
                }),
                encoding="utf-8",
            )
            os.utime(s2_fp, (mt + 4.0, mt + 4.0))
            w2 = client.get(f"/api/step6/harmony/{aid}/watch", params={"since_mtime": mt})
            d2 = w2.json()
            self.assertTrue(d2["changed"])
            self.assertEqual([e["chord_symbol"] for e in d2["analysis"]["events"]], ["C", "F", "G7", "C"])
            mt = float(d2["mtime"])

            # 5. Writing agent_commentary.json is auto-ingested live
            comm_fp = store_dir / "agent_commentary.json"
            comm_fp.write_text(
                json.dumps({
                    "form_sections": [{"start_measure": 1, "end_measure": 4, "label": "终止式"}],
                    "passages": [{"start_measure": 1, "end_measure": 4, "title": "正格终止", "key_summary": "C 大调", "intro": "C 大调四小节正格终止。"}],
                    "notes": [{"measure": 3, "end_measure": 4, "text": "第 3 小节 {V7} 解决至第 4 小节 {I}。"}],
                    "func_overrides": [],
                }, ensure_ascii=False),
                encoding="utf-8",
            )
            os.utime(comm_fp, (mt + 2.0, mt + 2.0))
            w3 = client.get(f"/api/step6/harmony/{aid}/watch", params={"since_mtime": mt})
            d3 = w3.json()
            self.assertTrue(d3["changed"])
            self.assertEqual(len(d3["analysis"]["commentary"]["passages"]), 1)
            self.assertEqual(len(d3["analysis"]["commentary"]["notes"]), 1)
        finally:
            shutil.rmtree(get_step6_store_dir() / aid, ignore_errors=True)

    def test_independent_form_analysis_and_live_sync(self) -> None:
        import json
        import os
        import shutil
        from fastapi.testclient import TestClient
        from app.server import app
        from app.step6_harmony.agent_cli import (
            apply_commentary_file_to_analysis,
            build_step6_agent_handoff_prompt,
            write_audit_dossier_file,
            write_modern_full_score_slices,
            write_modulation_summary_file,
        )
        from app.step6_harmony.pipeline import (
            analyze_musicxml_harmony,
            get_step6_store_dir,
            load_analysis,
            save_analysis,
        )

        res = analyze_musicxml_harmony(
            self.cadence_xml,
            source_label="cadence_form_live",
            style="classical",
            force_fallback=True,
        )
        aid = res["analysis_id"]
        save_analysis(res)
        store_dir = get_step6_store_dir() / aid
        try:
            mod_p, _ = write_modulation_summary_file(res)
            dos_p, _ = write_audit_dossier_file(res)
            rules_p, slices = write_modern_full_score_slices(res, chunk_bars=4)

            prompt = build_step6_agent_handoff_prompt(res, mod_p, dos_p, modern_rules_path=rules_p, modern_slices=slices)
            self.assertIn("handoff_task.md", prompt)
            self.assertLess(len(prompt), 500)
            task_txt = (store_dir / "handoff_task.md").read_text(encoding="utf-8")
            self.assertIn("NoteLens 运作方式与本套和声/曲式设计", task_txt)
            self.assertIn("允许联网查学术论文作宏观参考", task_txt)
            self.assertIn("独立并行：曲式结构精算", task_txt)
            self.assertIn("form_dossier.txt", task_txt)
            self.assertIn("form_prompt_rules.md", task_txt)
            self.assertIn(f"set-form {aid}", task_txt)
            self.assertTrue((store_dir / "form_analysis" / "form_dossier.txt").is_file())
            self.assertTrue((store_dir / "form_analysis" / "form_prompt_rules.md").is_file())

            client = TestClient(app)
            w0 = client.get(f"/api/step6/harmony/{aid}/watch", params={"since_mtime": 0})
            mt = float(w0.json()["mtime"])

            # Writing agent_form.json triggers live real-time sync into form_analysis & commentary.form_sections
            form_fp = store_dir / "agent_form.json"
            form_fp.write_text(
                json.dumps({
                    "form_type": "binary",
                    "home_key": "C major",
                    "macro_sections": [
                        {"label": "前句 A", "canonical": "A", "start_measure": 1, "end_measure": 2, "key": "C major"},
                        {"label": "后句 B", "canonical": "B", "start_measure": 3, "end_measure": 4, "key": "C major"},
                    ],
                    "fine_sections": [
                        {"label": "呈示动机", "canonical": "a1", "start_measure": 1, "end_measure": 2},
                        {"label": "正格终止", "canonical": "b1", "start_measure": 3, "end_measure": 4},
                    ],
                    "rationale": "四小节二部终止结构。",
                }, ensure_ascii=False),
                encoding="utf-8",
            )
            os.utime(form_fp, (mt + 2.0, mt + 2.0))
            w1 = client.get(f"/api/step6/harmony/{aid}/watch", params={"since_mtime": mt})
            d1 = w1.json()
            self.assertTrue(d1["changed"])
            fa = d1["analysis"]["form_analysis"]
            self.assertEqual(fa["form_type"], "binary")
            self.assertEqual(fa["form_type_zh"], "二部曲式")
            self.assertEqual(len(fa["macro_sections"]), 2)
            self.assertEqual(len(fa["fine_sections"]), 2)
            self.assertEqual(len(d1["analysis"]["commentary"]["form_sections"]), 2)

            # commentary_dossier.txt must now contain the locked form structure
            comm_dos_txt = (store_dir / "commentary_dossier.txt").read_text(encoding="utf-8")
            self.assertIn("已锁定的独立曲式结构", comm_dos_txt)
            self.assertIn("前句 A", comm_dos_txt)

            # Stage 3 set-commentary preserves locked macro form_sections while adding passages & notes
            comm_fp = store_dir / "agent_commentary.json"
            comm_fp.write_text(
                json.dumps({
                    "form_sections": [{"start_measure": 1, "end_measure": 4, "label": "粗分全段"}],
                    "passages": [{"start_measure": 1, "end_measure": 4, "title": "正格终止", "key_summary": "C 大调", "intro": "四小节终止。"}],
                    "notes": [{"measure": 3, "end_measure": 4, "text": "第 3 小节 {V7} 解决至 {I}。"}],
                }, ensure_ascii=False),
                encoding="utf-8",
            )
            apply_commentary_file_to_analysis(aid, comm_fp)
            final = load_analysis(aid)
            self.assertEqual([s["label"] for s in final["commentary"]["form_sections"]], ["前句 A", "后句 B"])
            self.assertEqual(len(final["commentary"]["passages"]), 1)
        finally:
            shutil.rmtree(store_dir, ignore_errors=True)

    def test_integrated_report_export_html_md_pdf_and_pop_mode(self) -> None:
        import json
        import shutil
        from fastapi.testclient import TestClient
        from app.server import app
        from app.step6_harmony.agent_cli import apply_commentary_file_to_analysis, apply_form_file_to_analysis
        from app.step6_harmony.pipeline import analyze_musicxml_harmony, get_step6_store_dir, load_analysis, save_analysis
        from app.step6_harmony.report_exporter import export_step6_analysis_report

        # 1. Classical mode: set-form -> set-commentary auto-exports HTML + MD + PDF, served via HTTP endpoints
        res = analyze_musicxml_harmony(
            self.cadence_xml,
            source_label="Beethoven_Test_Cadence",
            style="classical",
            force_fallback=True,
        )
        aid = res["analysis_id"]
        save_analysis(res)
        store_dir = get_step6_store_dir() / aid
        try:
            form_fp = store_dir / "agent_form.json"
            form_fp.write_text(
                json.dumps({
                    "form_type": "binary",
                    "home_key": "C major",
                    "macro_sections": [
                        {"label": "A 段", "canonical": "A", "start_measure": 1, "end_measure": 2, "key": "C major"},
                        {"label": "B 段", "canonical": "B", "start_measure": 3, "end_measure": 4, "key": "C major"},
                    ],
                    "fine_sections": [
                        {"label": "主题呈示", "canonical": "a1", "start_measure": 1, "end_measure": 2, "key": "C major", "elision_end": True},
                        {"label": "完满正格终止", "canonical": "b1", "start_measure": 2, "end_measure": 4, "key": "C major", "elision_start": True},
                    ],
                    "rationale": "四小节古典终止结构。",
                }, ensure_ascii=False),
                encoding="utf-8",
            )
            apply_form_file_to_analysis(aid, form_fp)

            comm_fp = store_dir / "agent_commentary.json"
            comm_fp.write_text(
                json.dumps({
                    "passages": [{"start_measure": 1, "end_measure": 4, "title": "正格终止", "key_summary": "C 大调", "intro": "由主和弦经下属、属七解决回主和弦。"}],
                    "notes": [{"measure": 3, "end_measure": 4, "text": "第 3 小节 {V7} 解决至第 4 小节 {I}。"}],
                }, ensure_ascii=False),
                encoding="utf-8",
            )
            apply_commentary_file_to_analysis(aid, comm_fp, auto_report=True)

            loaded = load_analysis(aid)
            rmeta = loaded.get("report_meta") or {}
            self.assertEqual(rmeta.get("mode"), "classical")
            html_fp = store_dir / "report" / "analysis_report.html"
            md_fp = store_dir / "report" / "analysis_report.md"
            pdf_fp = store_dir / "report" / "analysis_report.pdf"
            self.assertTrue(html_fp.is_file())
            self.assertTrue(md_fp.is_file())
            html_txt = html_fp.read_text(encoding="utf-8")
            self.assertIn("INTEGRATED HARMONIC &amp; FORMAL ANALYSIS", html_txt)
            self.assertIn("data:image/png;base64,", html_txt)
            self.assertIn(f"/api/step6/harmony/{aid}/report/pdf", html_txt)
            self.assertIn("<code class='harm-cell'>V7</code>", html_txt)
            self.assertIn("五、全曲调性架构、和声节奏与终止等级总结", html_txt)
            self.assertIn("六、待复核与高风险曲式/和声位置清单", html_txt)
            self.assertIn("终止叠入边界", html_txt)
            self.assertGreaterEqual(int(rmeta.get("risk_items_count") or 0), 1)

            client = TestClient(app)
            r_html = client.get(f"/api/step6/harmony/{aid}/report/html")
            self.assertEqual(r_html.status_code, 200)
            self.assertIn("text/html", r_html.headers.get("content-type", ""))
            self.assertIn("和声与曲式分析报告", r_html.text)

            r_pdf = client.get(f"/api/step6/harmony/{aid}/report/pdf")
            self.assertEqual(r_pdf.status_code, 200)
            self.assertIn("application/pdf", r_pdf.headers.get("content-type", ""))
            self.assertTrue(r_pdf.content.startswith(b"%PDF-"))
            self.assertGreater(len(r_pdf.content), 5000)
            self.assertTrue(pdf_fp.is_file())

            # 2. Pop / Band mode auto-switching
            loaded["style"] = "modern"
            loaded["form_analysis"]["form_type"] = "verse_chorus"
            loaded["form_analysis"]["form_type_zh"] = "主副歌体裁"
            loaded["form_analysis"]["macro_sections"] = [
                {"label": "主歌 Verse 1", "canonical": "Verse1", "start_measure": 1, "end_measure": 2, "key": "C major"},
                {"label": "副歌 Chorus 1", "canonical": "Chorus1", "start_measure": 3, "end_measure": 4, "key": "C major"},
            ]
            loaded["form_analysis"]["fine_sections"] = list(loaded["form_analysis"]["macro_sections"])
            pop_meta = export_step6_analysis_report(loaded, build_pdf=False)
            self.assertEqual(pop_meta["mode"], "pop_band")
            pop_html = html_fp.read_text(encoding="utf-8")
            self.assertIn("POP / BAND ARRANGEMENT ANALYSIS", pop_html)
            self.assertIn("流行编曲与和声曲式分析报告", pop_html)
            self.assertIn("编曲密度曲线", pop_html)
        finally:
            shutil.rmtree(store_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
