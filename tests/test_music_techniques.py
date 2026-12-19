"""Unit tests for 5-language (IT/DE/FR/EN/RU) musical playback-term normalization and MusicXML emission."""

from __future__ import annotations

import xml.etree.ElementTree as ET

from app.music_techniques import TempoState, normalize_direction_for_playback
from app.step4_omr.xml_compiler import build_musicxml


def test_five_language_techniques_and_mutes() -> None:
    cases = [
        # Pizzicato / Arco across 5 languages
        ("pizz.", "pizz.", "yes"),
        ("gezupft", "pizz.", "yes"),
        ("pincé", "pizz.", "yes"),
        ("plucked", "pizz.", "yes"),
        ("щипком", "pizz.", "yes"),
        ("arco", "arco", "no"),
        ("gestrichen", "arco", "no"),
        ("avec l'archet", "arco", "no"),
        ("bowed", "arco", "no"),
        ("смычком", "arco", "no"),
        # Mutes across 5 languages
        ("mit Dämpfer", "con sord.", None),
        ("avec sourdine", "con sord.", None),
        ("muted", "con sord.", None),
        ("с сурдиной", "con sord.", None),
        ("ohne Dämpfer", "senza sord.", None),
        ("ôtez la sourdine", "senza sord.", None),
        ("remove mute", "senza sord.", None),
        ("без сурдины", "senza sord.", None),
        ("снять сурдины", "senza sord.", None),
        # Bow position / style across 5 languages
        ("am Steg", "sul pont.", None),
        ("sur le chevalet", "sul pont.", None),
        ("near the bridge", "sul pont.", None),
        ("у подставки", "sul pont.", None),
        ("am Griffbrett", "sul tasto", None),
        ("poco flautato", "sul tasto", None),
        ("у грифа", "sul tasto", None),
        ("mit dem Holz", "col legno", None),
        ("with the wood", "col legno", None),
        ("древком", "col legno", None),
        ("gewöhnlich", "ord.", None),
        ("обыкновенно", "ord.", None),
        # Brass / Wind
        ("gestopft", "stopped", None),
        ("bouché", "stopped", None),
        ("закрыто", "stopped", None),
        ("Flatterzunge", "flutter-tongue", None),
        ("фруллато", "flutter-tongue", None),
    ]
    for raw, expected_txt, expected_pizz in cases:
        dirs, logs = normalize_direction_for_playback({"type": "words", "text": raw})
        assert len(dirs) == 1, (raw, dirs)
        assert dirs[0]["text"] == expected_txt, (raw, dirs[0])
        assert dirs[0].get("sound_pizzicato") == expected_pizz, (raw, dirs[0])
        assert len(logs) == 1, (raw, logs)


def test_dynamics_compound_and_splits() -> None:
    # Extended pure dynamics
    for raw, val in [("ffz", "ffz"), ("fffz", "fffz"), ("rffz", "rffz"), ("(mf)", "mf"), ("pianissimo", "pp"), ("sehr leise", "pp"), ("очень тихо", "pp")]:
        dirs, logs = normalize_direction_for_playback({"type": "words", "text": raw})
        assert len(dirs) == 1 and dirs[0]["type"] == "dynamics" and dirs[0]["val"] == val, (raw, dirs)
        assert dirs[0].get("sound_dynamics") is not None, (raw, dirs)
        assert len(logs) == 1

    # Compound modifier + dynamic
    for raw, exp_val, exp_pref in [
        ("poco f", "f", "poco"),
        ("meno f", "f", "meno"),
        ("più f", "f", "più"),
        ("poco ff", "ff", "poco"),
        ("sempre pp", "pp", "sempre"),
        ("poco a poco meno piano", "p", "poco a poco meno"),
    ]:
        dirs, logs = normalize_direction_for_playback({"type": "words", "text": raw})
        assert len(dirs) == 1 and dirs[0]["type"] == "dynamics", (raw, dirs)
        assert dirs[0]["val"] == exp_val and dirs[0].get("prefix") == exp_pref, (raw, dirs)
        assert dirs[0].get("sound_dynamics") is not None

    # Mixed phrase splits
    d_pd, l_pd = normalize_direction_for_playback({"type": "words", "text": "pizz. div."})
    assert len(d_pd) == 2 and d_pd[0]["text"] == "pizz." and d_pd[0]["sound_pizzicato"] == "yes" and d_pd[1]["text"] == "div.", d_pd
    assert len(l_pd) == 1

    d_im, l_im = normalize_direction_for_playback({"type": "words", "text": "I. marc."})
    assert len(d_im) == 2 and d_im[0]["text"] == "I." and d_im[1]["text"] == "marc.", d_im
    assert len(l_im) == 1

    d_pfm, l_pfm = normalize_direction_for_playback({"type": "words", "text": "poco f e marcato"})
    assert len(d_pfm) == 2 and d_pfm[0]["type"] == "dynamics" and d_pfm[0]["val"] == "f" and d_pfm[1]["text"] == "marcato", d_pfm
    assert len(l_pfm) == 1


def test_cresc_dim_5lang_and_guarded_fuzzy_protection() -> None:
    for raw, exp in [
        ("cresc. un pochett. al", "poco cresc."),
        ("comminciando, ma poco a poco cresc.", "poco a poco cresc."),
        ("dim molto", "dim. molto"),
        ("allmählich stärker", "poco a poco cresc."),
        ("en diminuant", "dim."),
        ("getting louder", "cresc."),
        ("затихая", "dim."),
        # Guarded fuzzy typos (len >= 5)
        ("pizzicatto", "pizz."),
        ("crescndo", "cresc."),
        ("marcatisimo", "marcatissimo"),
    ]:
        dirs, logs = normalize_direction_for_playback({"type": "words", "text": raw})
        assert len(dirs) == 1 and dirs[0]["text"] == exp, (raw, dirs)
        assert len(logs) == 1, (raw, logs)

    # Protected plain text & short words MUST NEVER be altered or fuzzy-matched
    for plain in ("div.", "a 2", "à 2", "I.", "Solo", "dolce", "espress.", "sonore", "lugubre", "patetico", "sul G", "sul A", "segue"):
        dirs, logs = normalize_direction_for_playback({"type": "words", "text": plain})
        assert len(dirs) == 1 and dirs[0]["text"] == plain and logs == [], (plain, dirs, logs)


def test_five_language_tempo_state_and_metric_modulation() -> None:
    ts = TempoState()
    # Start with German tempo -> translated to Italian + BPM tracked
    d1, _ = normalize_direction_for_playback({"type": "words", "text": "Sehr rasch"}, tempo_state=ts)
    assert d1[0]["text"] == "Allegro molto" and d1[0]["tempo_bpm"] == 156 and ts.initial_bpm == 156

    # French ritardando -> 'rit.' + slower transient BPM (keeps prev_steady=156)
    d2, _ = normalize_direction_for_playback({"type": "words", "text": "Cédez"}, tempo_state=ts)
    assert d2[0]["text"] == "rit." and d2[0]["tempo_bpm"] < 156 and ts.prev_steady_bpm == 156

    # Russian return to tempo -> 'a tempo' + restores 156!
    d3, _ = normalize_direction_for_playback({"type": "words", "text": "в прежнем темпе"}, tempo_state=ts)
    assert d3[0]["text"] == "a tempo" and d3[0]["tempo_bpm"] == 156

    # New steady tempo (English) -> 'Adagio' (58), then Tempo I -> restores 156!
    d4, _ = normalize_direction_for_playback({"type": "words", "text": "Slowly"}, tempo_state=ts)
    assert d4[0]["text"] == "Adagio" and d4[0]["tempo_bpm"] == 58
    d5, _ = normalize_direction_for_playback({"type": "words", "text": "Original tempo"}, tempo_state=ts)
    assert d5[0]["text"] == "Tempo I" and d5[0]["tempo_bpm"] == 156

    # Metric modulation (♩. = 𝅗𝅥.)
    ts2 = TempoState()
    ts2.set_steady(78)
    d6, l6 = normalize_direction_for_playback({"type": "words", "text": "(♩. = 𝅗𝅥.)"}, tempo_state=ts2)
    assert d6[0]["type"] == "metronome" and d6[0]["beat_unit"] == "quarter" and d6[0]["beat_unit_dot"] is True
    assert d6[0]["beat_unit_2"] == "half" and d6[0]["beat_unit_dot_2"] is True and d6[0]["tempo_bpm"] == 156
    assert len(l6) == 1

    # Relative French 'Un peu plus animé' must NOT be hijacked into absolute Allegro 132
    ts3 = TempoState()
    ts3.set_steady(72)
    d7, _ = normalize_direction_for_playback({"type": "words", "text": "Un peu plus animé"}, tempo_state=ts3)
    assert d7[0]["text"] != "Allegro" and d7[0]["tempo_bpm"] < 95, d7


def test_xml_compiler_toggle_on_and_off_dtd_clean() -> None:
    spec = {
        "part_id": "P1",
        "part_name": "Violins I",
        "metadata": {"title": "Test", "midi_program": 41, "instrument_sound": "strings.violin"},
        "n_staves": 1,
        "staves": [{"clef": "G2", "key_fifths": 0}],
        "measures": [
            {
                "global_m": 1,
                "time_sig": "12/8",
                "header_directions": [{"type": "words", "text": "Langsam"}],
                "voices": [{
                    "voice": 1,
                    "default_staff": 1,
                    "events": [
                        {
                            "kind": "note",
                            "pitch": "G4",
                            "type": "whole",
                            "dots": 1,
                            "directions_before": [
                                {"type": "words", "text": "pizz. div."},
                                {"type": "words", "text": "poco f"},
                                {"type": "words", "text": "ffz"},
                                {"type": "words", "text": "dolce"},
                            ],
                        }
                    ],
                }],
            },
            {
                "global_m": 2,
                "time_sig": "3/4",
                "header_directions": [{"type": "words", "text": "(♩. = 𝅗𝅥.)"}],
                "voices": [{
                    "voice": 1,
                    "default_staff": 1,
                    "events": [
                        {
                            "kind": "note",
                            "pitch": "G4",
                            "type": "half",
                            "dots": 1,
                            "directions_before": [{"type": "words", "text": "смычком"}],
                        }
                    ],
                }],
            },
        ],
    }

    # Enabled (default): converts all playable terms with 0 DTD violations
    xml_on, rep_on = build_musicxml(spec, normalize_playback_terms=True)
    assert rep_on["dtd_order_violations"] == 0, rep_on
    assert rep_on["playback_terms_normalized"] >= 6, rep_on
    r_on = ET.fromstring(xml_on)
    assert r_on.find(".//sound[@tempo='58']") is not None
    assert r_on.find(".//sound[@pizzicato='yes']") is not None
    assert r_on.find(".//sound[@pizzicato='no']") is not None
    assert r_on.find(".//dynamics/f") is not None
    assert r_on.find(".//dynamics/other-dynamics") is not None and r_on.findtext(".//dynamics/other-dynamics") == "ffz"
    assert r_on.find(".//metronome") is not None and len(r_on.findall(".//metronome/beat-unit")) == 2
    # 'dolce' and 'div.' stay as plain words
    all_words = [w.text for w in r_on.findall(".//words")]
    assert "dolce" in all_words and "div." in all_words
    # Original non-Italian texts deleted after replacement
    assert "Langsam" not in all_words and "смычком" not in all_words

    # Disabled: preserves raw text verbatim with 0 conversions
    xml_off, rep_off = build_musicxml(spec, normalize_playback_terms=False)
    assert rep_off["dtd_order_violations"] == 0 and rep_off["playback_terms_normalized"] == 0
    r_off = ET.fromstring(xml_off)
    off_words = [w.text for w in r_off.findall(".//words")]
    assert "Langsam" in off_words and "pizz. div." in off_words and "смычком" in off_words
    assert r_off.find(".//sound[@pizzicato]") is None


if __name__ == "__main__":
    test_five_language_techniques_and_mutes()
    test_dynamics_compound_and_splits()
    test_cresc_dim_5lang_and_guarded_fuzzy_protection()
    test_five_language_tempo_state_and_metric_modulation()
    test_xml_compiler_toggle_on_and_off_dtd_clean()
    print("ALL_MUSIC_TECHNIQUES_TESTS_PASSED")
