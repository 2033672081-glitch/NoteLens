"""Step 4b: VLM window-by-window detailed score reading, state carry-over, and overlap stitching."""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import re
import threading
import time
from pathlib import Path
from typing import Any

from app.llm_client import (
    LLMError,
    _apply_thinking_control,
    _build_client,
    _extract_choice_info,
    _post_with_retry,
    _step_down_thinking_param,
    prepare_image_for_api,
)
from app.llm_config import (
    load_config,
    resolved_base_url,
    resolved_model,
    resolved_temperature,
)
from app.step4_omr.copista_draft import (
    check_strict_local_fastpath,
    classify_unit_density_tier,
    is_drum_kit_job,
    is_percussion_job,
    is_tab_only_job,
    is_tab_pair_job,
    is_vocal_job,
    plan_low_multi_strip_batches,
    render_single_bar_windows_for_unit,
)
from app.step4_omr.schema import (
    Step4UnitJob,
    atomic_write_json,
    event_quarters,
    load_json_if_exists,
    parse_time_sig,
)

SKILL_PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "step4_read_skill.md"


def load_skill_prompt() -> str:
    return SKILL_PROMPT_PATH.read_text(encoding="utf-8")


def call_vision_with_override(
    images: list[tuple[bytes, str]],
    prompt: str,
    *,
    system_prompt: str,
    model_override: str | None = None,
    enable_thinking_override: bool | None = None,
    thinking_effort: str | None = None,
    max_tokens: int = 12000,
    temperature: float = 0.1,
    json_mode: bool = True,
    min_timeout: float = 180.0,
) -> dict[str, Any]:
    """Call the configured OpenAI-compatible vision endpoint with optional model override."""
    cfg = load_config(mask_key=False)
    model = (model_override or "").strip() or resolved_model(cfg, vision=True)
    if not model:
        raise LLMError("未填写视觉模型名，请在 outputs/llm_config.json 中配置或传入 --model-4b")

    detail = str(cfg.get("image_detail") or "high").strip().lower()
    content_blocks: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for raw_b, raw_mime in images:
        prep_b, prep_mime, _ = prepare_image_for_api(raw_b, raw_mime, max_side=2800)
        b64 = base64.b64encode(prep_b).decode("ascii")
        img_obj: dict[str, Any] = {"url": f"data:{prep_mime};base64,{b64}"}
        if detail in ("high", "auto", "low"):
            img_obj["detail"] = detail
        content_blocks.append({"type": "image_url", "image_url": img_obj})

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": content_blocks},
    ]

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
    }
    temp = resolved_temperature(cfg, override=temperature)
    if temp is not None:
        payload["temperature"] = temp
    if max_tokens > 0:
        payload["max_tokens"] = int(max_tokens)
    if json_mode:
        payload["response_format"] = {"type": "json_object"}

    enable_thinking = bool(cfg.get("enable_thinking", False)) if enable_thinking_override is None else bool(enable_thinking_override)
    base_url_str = resolved_base_url(cfg)
    base_low = (base_url_str or "").lower()
    model_low = (model or "").lower()
    fast_key = _apply_thinking_control(payload, base_url_str, model, enable_thinking=enable_thinking)
    if enable_thinking:
        # Explicitly enable thinking for OpenAI-compatible gateways that default it off
        if "openrouter.ai" in base_low:
            eff_req = str(thinking_effort or "medium").strip().lower()
            payload["reasoning"] = {"effort": eff_req if eff_req in ("low", "medium", "high") else "medium"}
            fast_key = "reasoning"
        elif "api.deepseek.com" in base_low or model_low.startswith("deepseek-"):
            if "reasoner" not in model_low:
                payload["thinking"] = {"type": "enabled"}
                fast_key = "thinking"
        elif ("dashscope.aliyuncs.com" in base_low or "qwen3" in model_low or "qvq" in model_low) and ("qwen3" in model_low or "qvq" in model_low):
            payload["enable_thinking"] = True
            fast_key = "enable_thinking"
        elif "volces.com" in base_low or "ark." in base_low or "open.bigmodel.cn" in base_low or "api.moonshot.cn" in base_low or "kimi-k2" in model_low:
            payload["thinking"] = {"type": "enabled"}
            fast_key = "thinking"
        elif "generativelanguage.googleapis.com" in base_low or "gemini" in model_low or "api.openai.com" in base_low or "gpt-5" in model_low:
            eff_req = str(thinking_effort or "medium").strip().lower()
            payload["reasoning_effort"] = eff_req if eff_req in ("low", "medium", "high") else "medium"
            fast_key = "reasoning_effort"
        # Thinking mode needs headroom without letting models burn 48k in loops
        payload.pop("response_format", None)
        payload["max_tokens"] = max(int(payload.get("max_tokens") or 0), 16384)
    eff_min_timeout = max(min_timeout, 240.0) if enable_thinking else min_timeout

    t0 = time.perf_counter()
    with _build_client(cfg, min_timeout=eff_min_timeout) as client:
        for _fb in range(3):
            try:
                data = _post_with_retry(client, payload, int(cfg.get("max_retries", 2)))
                break
            except LLMError as exc:
                err_s = str(exc)
                # Graceful fallback if provider rejects reasoning_effort level, response_format, or fast_key
                if "400" in err_s:
                    changed = _step_down_thinking_param(payload, fast_key)
                    if json_mode and "response_format" in payload and ("response_format" in err_s or "json_object" in err_s):
                        payload.pop("response_format", None)
                        changed = True
                    if changed:
                        continue
                    raise
                elif enable_thinking and payload.get("reasoning_effort") == "medium" and any(
                    k in err_s for k in ("Server disconnected", "UNEXPECTED_EOF", "RemoteProtocolError", "ReadTimeout", "timed out")
                ):
                    # Long medium-thinking stream dropped by gateway: gracefully step down to 'low' once
                    payload["reasoning_effort"] = "low"
                    data = _post_with_retry(client, payload, 1)
                    break
                else:
                    raise
    elapsed = round(time.perf_counter() - t0, 2)
    text, reasoning, finish_reason = _extract_choice_info(data)
    return {
        "text": text,
        "reasoning": reasoning,
        "finish_reason": finish_reason,
        "truncated": finish_reason == "length",
        "model": data.get("model", model),
        "usage": data.get("usage", {}),
        "elapsed_sec": elapsed,
    }


def _scan_json_dicts(text: str) -> list[tuple[dict[str, Any], int]]:
    """Extract all top-level JSON objects from text via JSONDecoder.raw_decode (immune to Extra data / prose braces)."""
    dec = json.JSONDecoder()
    found: list[tuple[dict[str, Any], int]] = []
    n = len(text)
    pos = 0
    while pos < n:
        idx = text.find("{", pos)
        if idx < 0:
            break
        try:
            obj, end = dec.raw_decode(text, idx)
        except json.JSONDecodeError:
            pos = idx + 1
            continue
        if isinstance(obj, dict):
            found.append((obj, end - idx))
        pos = max(end, idx + 1)
    return found


def _pick_best_json_dict(candidates: list[tuple[dict[str, Any], int]]) -> dict[str, Any] | None:
    if not candidates:
        return None
    # Prefer a dict with a non-empty 'measures' list (Step 4b/4c primary payload);
    # when duplicated by a relay, take the largest / last valid one rather than crashing on Extra data.
    with_nonempty_measures = [
        c for c in candidates if isinstance(c[0].get("measures"), list) and len(c[0]["measures"]) > 0
    ]
    if with_nonempty_measures:
        return max(with_nonempty_measures, key=lambda c: c[1])[0]
    with_measures = [c for c in candidates if "measures" in c[0]]
    if with_measures:
        return max(with_measures, key=lambda c: c[1])[0]
    return max(candidates, key=lambda c: c[1])[0]


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Robustly parse a JSON object from LLM text (handles <think> blocks, markdown fences, trailing commas, and Extra data)."""
    s = (raw_text or "").strip()
    if not s:
        raise ValueError("Empty LLM response")

    # If a relay leaked <think>...</think> into content, prioritize the segment after the last </think>.
    segments: list[str] = []
    if "</think>" in s.lower():
        m_th = list(re.finditer(r"</think>", s, flags=re.IGNORECASE))
        if m_th:
            after_think = s[m_th[-1].end() :].strip()
            if after_think:
                segments.append(after_think)
    segments.append(s)

    last_err: Exception | None = None
    for seg in segments:
        # 1. Fast path: entire segment is already valid JSON
        try:
            obj = json.loads(seg)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError as exc:
            last_err = exc

        # 2. Non-greedy fenced blocks (```json ... ```), supporting multiple fences without merging them
        fenced_candidates: list[tuple[dict[str, Any], int]] = []
        for m in re.finditer(r"```(?:json)?\s*(.*?)\s*```", seg, flags=re.DOTALL | re.IGNORECASE):
            block = m.group(1).strip()
            if not block:
                continue
            fenced_candidates.extend(_scan_json_dicts(block))
            if not fenced_candidates:
                cleaned_block = re.sub(r",\s*([}\]])", r"\1", block)
                fenced_candidates.extend(_scan_json_dicts(cleaned_block))
        best = _pick_best_json_dict(fenced_candidates)
        if best is not None:
            return best

        # 3. Direct raw_decode scan over segment (handles concatenated JSON / Extra data / prose with braces)
        scanned = _scan_json_dicts(seg)
        best = _pick_best_json_dict(scanned)
        if best is not None:
            return best

        # 4. Retry raw_decode after removing trailing commas before ] or }
        cleaned = re.sub(r",\s*([}\]])", r"\1", seg)
        if cleaned != seg:
            scanned_clean = _scan_json_dicts(cleaned)
            best = _pick_best_json_dict(scanned_clean)
            if best is not None:
                return best

    if last_err is not None:
        raise last_err
    raise ValueError("No valid JSON object found in LLM response")


def _compact_anchors_for_prompt(anchors: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Trim verbose fields from 4a anchors so prompt tokens stay tight and scannable."""
    out: list[dict[str, Any]] = []
    for a in anchors:
        item: dict[str, Any] = {
            "id": a["anchor_id"],
            "st": a["staff"],
            "v": a["voice"],
            "k": a["kind"],
            "t": a["type_draft"],
        }
        if a.get("pitch_draft"):
            item["p"] = a["pitch_draft"]
        if a.get("staff_pos") is not None:
            item["pos"] = a["staff_pos"]
        if a.get("dots"):
            item["dots"] = a["dots"]
        if a.get("chord"):
            item["ch"] = True
        if a.get("grace"):
            item["gr"] = True
        if a.get("accidental_draft"):
            item["acc"] = a["accidental_draft"]
        if a.get("tuplet_draft"):
            item["tup"] = a["tuplet_draft"]
        if a.get("stem"):
            item["stem"] = a["stem"]
        if a.get("ties_draft"):
            item["ties"] = a["ties_draft"]
        out.append(item)
    return out


def _initial_entry_state(
    job: Step4UnitJob,
    prev_state: dict[str, Any] | None,
    *,
    is_new_page: bool = False,
    staves_matched: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build window entry_state with strict page-level fault isolation.
    Prefer 4a Copista detected_clef over Step 2 prior_clef so 4b reads pitches under the true printed clef."""
    ts_init = None
    for ts_p in job.time_signatures_prior:
        if int(ts_p.get("bar_in_system") or 0) == 1 and ts_p.get("value"):
            ts_init = str(ts_p["value"])
            break

    det_clef_by_staff: dict[int, str] = {}
    eff_fifths_by_staff: dict[int, int] = {}
    tab_staves = {st.staff_local_idx for st in job.staves if str(st.clef or "").strip().upper() == "TAB"}
    for sm in staves_matched or []:
        sk_m = int(sm.get("staff_local_idx") or 1)
        _eff_cl = sm.get("effective_clef") or sm.get("detected_clef")
        if _eff_cl and sk_m not in tab_staves:
            det_clef_by_staff[sk_m] = str(_eff_cl)
        if sm.get("effective_key_fifths") is not None and sk_m not in tab_staves:
            try:
                eff_fifths_by_staff[sk_m] = int(sm["effective_key_fifths"])
            except (TypeError, ValueError):
                pass

    from app.step4_omr.copista_draft import resolve_c_clef_conflict

    if not is_new_page and prev_state and isinstance(prev_state, dict) and prev_state.get("staves"):
        st_list = [dict(x) for x in prev_state["staves"]]
        if len(st_list) == job.n_staves:
            prior_by_sk = {st.staff_local_idx: st.clef for st in job.staves}
            for item in st_list:
                sk = int(item.get("staff") or 1)
                if sk in det_clef_by_staff:
                    item["clef"] = resolve_c_clef_conflict(prior_by_sk.get(sk), det_clef_by_staff[sk]) or det_clef_by_staff[sk]
                if sk in eff_fifths_by_staff and item.get("fifths") is None:
                    item["fifths"] = eff_fifths_by_staff[sk]
            return {
                "time_sig": ts_init or prev_state.get("time_sig"),
                "staves": st_list,
                "open_slurs": list(prev_state.get("open_slurs") or []),
                "open_ties": list(prev_state.get("open_ties") or []),
                "open_wedges": list(prev_state.get("open_wedges") or []),
            }

    fallback_ts = ts_init or (prev_state.get("time_sig") if isinstance(prev_state, dict) else None)
    if not fallback_ts and job.time_signatures_prior:
        fallback_ts = str(job.time_signatures_prior[0].get("value") or "") or None

    return {
        "time_sig": fallback_ts,
        "staves": [
            {
                "staff": st.staff_local_idx,
                "clef": resolve_c_clef_conflict(st.clef, det_clef_by_staff.get(st.staff_local_idx)) or st.clef,
                "fifths": eff_fifths_by_staff.get(st.staff_local_idx, st.key_fifths),
            }
            for st in job.staves
        ],
        "open_slurs": [],
        "open_ties": [],
        "open_wedges": [],
    }


def _is_guitar_or_bass_job(job: Step4UnitJob) -> bool:
    probe = f"{job.canonical_instrument or ''} {job.label_zh or ''}".lower()
    if any(ex in probe for ex in (
        "double bass", "contrabass", "string bass", "bassoon", "bass clarinet",
        "bass trombone", "bass drum", "bass voice", "低音提琴", "巴松", "大鼓",
    )):
        return False
    return any(k in probe for k in ("guitar", "electric bass", "bass guitar", "ukulele", "banjo", "吉他", "贝斯")) or (
        probe.strip() in ("bass", "e.bass", "ebass")
    )


def _is_jazz_horn_job(job: Step4UnitJob) -> bool:
    probe = f"{job.canonical_instrument or ''} {job.label_zh or ''}".lower()
    return any(k in probe for k in ("trumpet", "trombone", "sax", "flugelhorn", "cornet", "小号", "长号", "萨克斯"))


CONTEMPORARY_MUSICXML_PROMPT_ADDENDUM = (
    "CONTEMPORARY / EXTENDED NOTATION MODE (MusicXML 4.0 FULL — OPT-IN ACTIVE): "
    "Transcribe ONLY symbols visibly printed on the image (never invent techniques). "
    "For an unfamiliar contemporary symbol or playing technique, you may run AT MOST 1 web lookup per symbol type "
    "to verify its standard MusicXML 4.0 / SMuFL meaning (NEVER search this piece's score/MIDI or guess notes from composer style). "
    "Available MusicXML 4.0 extended fields: "
    "(1) Feathered beams: event `beam_fan`: \"accel\"|\"rit\" on the first note of the feathered group; "
    "(2) Full 41-value microtone accidentals: `accidental` accepts all W3C MusicXML 4.0 values "
    "(`quarter-sharp`, `quarter-flat`, `three-quarters-sharp`, `three-quarters-flat`, `sharp-up`, `sharp-down`, "
    "`flat-up`, `flat-down`, `natural-up`, `natural-down`, `double-sharp-up/down`, `flat-flat-up/down`, `arrow-up/down`, "
    "`triple-sharp`, `triple-flat`, `slash-quarter-sharp`, `slash-sharp`, `slash-flat`, `double-slash-flat`, "
    "`sharp-1/2/3/5`, `flat-1/2/3/4`, `sori`, `koron`, `other`) + optional float `alter` (e.g. `0.5`, `-0.5`, `0.25`) + `accidental_smufl`; "
    "(3) Custom noteheads & SMuFL: `notehead` (28 standard shapes or `other`) + `notehead_smufl` + `notehead_text`; "
    "(4) Nested tuplets: `tuplets`: `[{\"actual\":5,\"normal\":4,\"number\":1,\"action\":\"start\"}, {\"actual\":3,\"normal\":2,\"number\":2,\"action\":\"start\"}]`; "
    "(5) Laissez vibrer / non-arpeggiate / ornament accidentals: `ties`: `[\"let-ring\"]` (or `let_ring:true`), `non_arpeggiate`: `\"top\"|\"bottom\"`, `accidental_mark`, `ornament_accidental`; "
    "(6) Extended articulations/ornaments/technical/notations: `soft-accent`, `breath-mark`/`caesura` dicts (`{\"type\":\"breath-mark\",\"value\":\"salzedo\"}`), "
    "`other-articulation`/`other-ornament`/`other-technical`/`other_notation` with `smufl`; "
    "ornaments `delayed-inverted-turn`, `vertical-turn`, `inverted-vertical-turn`, `shake`, `haydn`; "
    "glissando/slide dicts `{\"type\":\"start\"|\"stop\",\"line_type\":\"solid\"|\"dashed\"|\"dotted\"|\"wavy\",\"text\":\"...\"}`; "
    "technical `harmonic` (`harmonic_type`: `natural`|`artificial`, `harmonic_pitch`: `base-pitch`|`touching-pitch`|`sounding-pitch`), "
    "`fingernails`, `golpe`, `barre`, `brass-bend`, `flip`, `smear`, `half-muted`, `harmon-mute`, `hole` (`hole_type`/`hole_closed`/`hole_shape`), `arrow`, `handbell`; "
    "(7) Extended directions: `bracket` (`bracket_type`, `line_end`, `line_type`, `text`), `harp_pedals`, `damp`, `damp_all`, `eyeglasses`, `staff_divide` (`down`|`up`|`up-down`), "
    "`words` with `enclosure` (`rectangle`|`square`|`oval`|`circle`|...), `principal_voice` (`Hauptstimme`/`Nebenstimme`), `string_mute` (`on`/`off`), "
    "`percussion` (`beater`/`stick`/`membrane`/`metal`/`wood`/`pitched`/`glass`/`effect`/`other-percussion`), "
    "`scordatura`, `accordion_registration`, `symbol` (`smufl`), `other_direction` (`text`/`smufl`), complex `metronome` (`metronome_notes_left`, `metronome_notes_right`); "
    "(8) Extended meters, keys, staves & timed bars: additive/compound `time_sig` (`\"4+4+3/16\"`, `\"2/4+3/8\"`), irrational meters (`\"5/12\"`, `\"2/6\"`), "
    "unmetered `time_sig: \"senza-misura\"` (or `senza_misura: true`), interchangeable/special meters (`{\"time_sig\":\"3/4\",\"interchangeable\":\"6/8\",\"symbol\":\"single-number\"}`), "
    "polytonal/polymetric `staff_keys`/`staff_times`, non-traditional/microtonal `custom_key: [{\"step\":\"F\",\"alter\":0.5,\"accidental\":\"quarter-sharp\"}]`, "
    "clef `none`/`jianpu` (plus `size\":\"cue\"`/`after_barline:true`), `staff_type` (`ossia`/`cue`/`editorial`) & `line_details`, "
    "mid-bar `barline_before`/`barline_after` (`location=\"middle\"`, `dashed`/`tick`/`short`), barline `fermata`/`segno`/`coda`/`wavy_line`, "
    "inverted `fermata` (`{\"type\":\"inverted\"}`), dashed/dotted `slurs`/`ties` (`line_type`), `beat_repeat`, dotted `tuplet` (`normal_dots`), "
    "extended note types (`maxima`/`long`/`512th`/`1024th`), `tremolo_smufl` (Z-roll), note-level `dynamics`, vocal `lyrics` (`laughing:true`/`humming:true`), "
    "`play_ipa`/`semi_pitched` (`high`..`very-low`), `figured_bass`, and timed free bars (`duration_seconds`: `8`, optional `duration_seconds_text`: `\"ca. 8\\\"\"`)."
)


def build_track_and_band_prompt_addenda(job: Step4UnitJob) -> str:
    """Build 3-tier dynamic OMR prompt addenda:
    - Tier 1 (Universal): compact shorthand rules (%/multi-rest/rehearsal/cue/D.S./Coda).
    - Tier 2 (Per-Track-Type): ONLY injected for matching instrument/staff type (Drum Kit, TAB, Guitar/Bass, Brass).
    - Tier 3 (Strict opt-in): band_extension=True (Band/Jazz priors) and contemporary_extension=True (MusicXML 4.0 extended notation)."""
    parts: list[str] = []
    drum_kit = is_drum_kit_job(job)
    tab_only = is_tab_only_job(job)
    tab_pair = is_tab_pair_job(job)
    band_on = bool(getattr(job, "band_extension", False))
    contemp_on = bool(getattr(job, "contemporary_extension", False))

    # Tier 1 — Universal compact engraving shorthand (benefits both classical and Band/Jazz scores)
    parts.append(
        "UNIVERSAL SHORTHAND: Boxed rehearsal letters/numbers -> header_directions {type:'rehearsal', text:'A'}; "
        "single-bar repeat '%' -> measure_repeat:1 (or 2 for '//', 'stop' when normal bars resume); "
        "multi-bar rest -> multiple_rest:N; small cue notes -> cue:true; navigation words D.S./D.C./to Coda/Fine -> words or segno/coda; "
        "pass conditions (e.g. '1x tacet', '2,4,6x') -> words (or event time_only:'2')."
    )

    # Tier 2 — Per-Track-Type dynamic injection (0 tokens on classical strings/woodwinds/piano)
    if drum_kit:
        drum_txt = (
            "DRUM KIT (5-LINE GM CHANNEL-10): Omit 'pitch' and 'accidental'. For EVERY drum hit set "
            "'drum_piece' using canonical GM keys ('kick', 'snare', 'sidestick', 'hihat_closed', 'hihat_open', "
            "'hihat_pedal', 'crash', 'crash2', 'ride', 'ride_bell', 'tom_high', 'tom_mid', 'tom_floor', "
            "'tom_low', 'splash', 'china', 'cowbell', 'tambourine', 'clap'), PLUS visual 'unpitched_display' "
            "and non-oval 'notehead' ('x', 'circle-x', 'diamond', 'triangle'). "
            "Split simultaneous limbs cleanly into Voice 1 (hands/cymbals/snare/toms, stem:'up') and "
            "Voice 2 (feet: kick/hihat_pedal, stem:'down'); each voice must sum independently to exact bar beats!"
        )
        if band_on:
            drum_txt += (
                " JAPANESE BAND DRUM PRIOR: Even if a bass clef (F4) is printed on the left edge of a Drum Kit staff, "
                "treat it as a standard 5-line Drum Kit (bottom space F4=kick, 3rd space C5=snare, top space/above G5 x=hihat, A5 x=crash)."
            )
        parts.append(drum_txt)

    if tab_pair or tab_only:
        n_str = int(getattr(job, "tab_lines", 0) or (4 if "bass" in (job.canonical_instrument or job.label_zh or "").lower() else 6))
        if tab_pair:
            parts.append(
                f"5-LINE + {n_str}-LINE TAB PAIR (LOCKSTEP MATHEMATICAL READING): "
                f"Staff 1 is standard 5-line notation (voice 1, written pitch); Staff 2 is {n_str}-line TAB (voice 5). "
                f"MusicXML string numbering: string=1 is the TOP line (highest pitch string), string={n_str} is the BOTTOM line (lowest pitch string); "
                f"fret is the exact integer (0..24) printed on that line! "
                f"On Staff 2 emit BOTH 'string', 'fret', AND sounding 'pitch' matching (string, fret) in standard tuning "
                f"({'E1-A1-D2-G2' if n_str == 4 else 'E2-A2-D3-G3-B3-E4'}). "
                f"MATHEMATICALLY CROSS-CHECK EVERY BEAT: Staff 1 written pitch (1 octave above sounding for Guitar/Bass) MUST match Staff 2 (string, fret)! "
                f"In Japanese band scores, stem-only repeated eighth-note beams (headless stems continuing the previous note/fret) MUST be transcribed as normal pitched/fretted eighth notes repeating that pitch/fret — use 'notehead':'slash' ONLY for true diagonal slash strums ('/') with no fret digit. "
                f"Record playing techniques in event 'band_techniques[]' ('C'=full bend, 'H.C.'=half bend, 'C.U.'=pre-bend, 'C.D.'=release, "
                f"'H'=hammer-on, 'P'=pull-off, 'S'=slide, 'T'=tap, 'N.H.'/'A.H.'=harmonic, 'dead'/'ブラッシング'=muted X notehead, 'vib.'=vibrato), "
                f"strum arrows as 'arpeggiate':'up'|'down', and 'P.M.'/'ブリッジ・ミュート' / 'Dist.'/'Clean'/'Slap' in directions."
            )
        else:
            parts.append(
                f"{n_str}-LINE TAB STAFF: MusicXML string=1 is the TOP line (highest pitch), string={n_str} is the BOTTOM line (lowest pitch). "
                f"For every fret digit emit 'string' (1..{n_str}), 'fret' (0..24), and sounding 'pitch' in standard tuning. "
                f"Record techniques in 'band_techniques[]' ('C','H.C.','H','P','S','T','N.H.','A.H.','dead','vib.') and P.M./Dist./Clean in directions."
            )
    elif _is_guitar_or_bass_job(job):
        parts.append(
            "GUITAR/BASS TRACK: Record chord symbols above the staff into measure 'harmonies[]', rhythm slash comping via "
            "'slash_notation':'start_no_stems'|'start_stems'|'stop', techniques in 'band_techniques[]' ('C','H','P','S','T','N.H.','dead','vib.'), "
            "and tone/mute cues ('Dist.','Overdrive','Clean','Slap','P.M.') in directions."
        )

    if band_on and _is_jazz_horn_job(job):
        parts.append(
            "JAZZ BRASS/HORN ARTICULATIONS & MUTES: Capture jazz inflections in 'articulations[]' ('scoop','plop','doit','falloff') "
            "and brass mutes verbatim in directions ('in Harmon (no stem)','Harmon (stem in)','Cup mute','Straight mute','Bucket mute','Plunger','open')."
        )

    # Tier 3 — Strictly band_extension=True isolated priors
    if band_on:
        if int(job.unit_idx) == 1:
            parts.append(
                "BAND TOP-STAFF CHORD SYMBOLS & FRET DIAGRAMS (MANDATORY): Extract EVERY chord symbol printed above the staff — INCLUDING on whole-rest measures! — "
                "into measure.harmonies[] as [{\"chord\": \"Em-6\", \"beat\": 1}, {\"chord\": \"E7+9\", \"beat\": 3}] (preserve exact spelling like Em-6, E7+9, Cm7-5, F△7, D/F#, N.C.). "
                "When a guitar/ukulele chord fret grid diagram is printed above a chord symbol, attach `frame`: "
                "{\"frame_strings\":6,\"frame_frets\":4,\"first_fret\":1,\"frame_notes\":[{\"string\":6,\"fret\":0},{\"string\":5,\"fret\":2,\"fingering\":\"2\",\"barre\":\"start\"}]}. "
                "NEVER put chord symbols into lyrics or drop chords on resting bars!"
            )
        parts.append(
            "BAND/JAZZ STYLE PRIOR: Preserve Swing/Shuffle/Straight 8ths tempo feel directions, comping slash notation ('slash_notation'), "
            "timbre labels (Dist./Clean/Overdrive/Slap/Organ/Strings/E.P.), and Japanese shorthand (C/Cho., H.C., ブラッシング, ブリッジ・ミュート) verbatim."
        )

    if contemp_on:
        parts.append(CONTEMPORARY_MUSICXML_PROMPT_ADDENDUM)

    return "\n".join(parts) + "\n"


def _build_window_prompt(
    job: Step4UnitJob,
    win_meta: dict[str, Any],
    m_anchors: dict[int, list[dict[str, Any]]],
    entry_state: dict[str, Any],
    dual_image: bool,
    staves_matched: list[dict[str, Any]] | None = None,
    trust_mode: str = "vlm_first",
    m_density: dict[int, dict[str, Any]] | None = None,
) -> str:
    win_ms = win_meta.get("measures_in_window") or []
    gm_list = [int(mw["global_m"]) for mw in win_ms]
    bar_nums_in_sys = {int(mw["bar_in_system"]) for mw in win_ms}

    # Filter prior time signatures / inline changes relevant to this system
    ts_priors = [
        t for t in job.time_signatures_prior
        if int(t.get("bar_in_system") or 0) in bar_nums_in_sys or int(t.get("bar_in_system") or 0) == 1
    ]
    inline_rel = [
        ch for ch in job.inline_changes
        if int(ch.get("bar_in_system") or 0) in bar_nums_in_sys
    ]

    draft_by_m = [
        {
            "global_m": int(mw["global_m"]),
            "bar_in_system": int(mw["bar_in_system"]),
            "is_overlap": bool(mw.get("is_overlap_left") or mw.get("is_overlap_right")),
            "copista_anchors": _compact_anchors_for_prompt(m_anchors.get(int(mw["global_m"])) or []),
        }
        for mw in win_ms
    ]

    ctx = {
        "instrument": job.canonical_instrument or job.label_zh,
        "label_zh": job.label_zh,
        "unit_kind": job.unit_kind,
        "n_staves": job.n_staves,
        "is_unpitched": job.is_unpitched,
        "track_ids": job.track_ids,
        "players": job.players,
        "page_no": job.page_no,
        "system_idx": job.system_idx,
        "measures_expected": gm_list,
        "has_clef_key_reminder_strip": bool(win_meta.get("has_clef_key_reminder")),
        "clef_key_may_changed": bool(win_meta.get("clef_key_may_changed")),
        "copista_detected_staves_clefs": [
            {"staff": s.get("staff_local_idx"), "detected_clef": s.get("detected_clef"), "prior_clef": s.get("prior_clef")}
            for s in (staves_matched or [])
        ],
        "copista_4a_clef_events": [
            ce
            for s in (staves_matched or [])
            for ce in (s.get("clef_events") or [])
            if int(ce.get("global_m") or 0) in set(gm_list)
        ],
        "entry_state": entry_state,
        "step2_time_sig_priors_verify_on_image": ts_priors,
        "step2_tempos_on_system": job.tempos_prior if 1 in bar_nums_in_sys else [],
        "step2_rehearsal_marks": job.rehearsal_marks_prior if 1 in bar_nums_in_sys else [],
        "step2_inline_changes": inline_rel,
        "copista_4a_draft": draft_by_m,
    }
    if (
        bool(getattr(job, "band_extension", False))
        or is_drum_kit_job(job)
        or is_tab_only_job(job)
        or is_tab_pair_job(job)
    ):
        ctx["staff_type"] = job.staff_type
        ctx["is_tab_pair"] = is_tab_pair_job(job)
        ctx["tab_lines"] = int(getattr(job, "tab_lines", 0) or 0)
        ctx["band_extension"] = bool(getattr(job, "band_extension", False))
    if bool(getattr(job, "contemporary_extension", False)):
        ctx["contemporary_extension"] = True

    vlm_direct_no_anchors = is_drum_kit_job(job) or is_tab_only_job(job)
    if vlm_direct_no_anchors:
        img_note = (
            "Attached: Image 1 is the 3x-4x ZOOMED clean engraved window (orange ticks ONLY in top banner); "
            "Image 2 is the zoomed color-coded staff-line guide (Copista-28m pitch anchors are intentionally disabled for Drum Kit/TAB — read directly from Image 1 + Image 2!). "
            if dual_image
            else "Attached: Zoomed window image with color-coded staff-line guide (read directly from the image). "
        )
    else:
        img_note = (
            "Attached: Image 1 is the 3x-4x ZOOMED clean engraved window (orange ticks ONLY in top banner — check barlines/repeats/dots/slurs/beams here!); "
            "Image 2 is the zoomed 5-color staff-line guide + Copista-28m anchor overlay (#id:pitch/dur). "
            if dual_image
            else "Attached: Zoomed window image with 5-color staff-line guide + Copista-28m anchor overlay (#id:pitch/dur). "
        )

    trust_note = (
        "TRUST PRIORITY (HIGH MODEL WEIGHT): Image 1 (zoomed clean original score) is your PRIMARY ground truth. "
        "Treat Image 2 and 4a Copista anchors ONLY as position indices and missed-note cross-checks. "
        "Whenever Image 1 clearly shows different pitches, double-stops/chords, accidentals, mid-bar clefs, grace notes, "
        "tuplets, dynamics, or rhythms than the 4a draft, trust your direct visual reading and override 4a freely.\n"
        if str(trust_mode or "").strip().lower() == "vlm_first"
        else ""
    )

    vocal_note = (
        "VOCAL/LYRICS TRACK: Transcribe EVERY sung lyric syllable (preserving exact UTF-8 diacritics/CJK/Cyrillic/Kana/Hangul) "
        "into event.lyrics[] strictly aligned to the exact primary notehead vertically above/below each syllable "
        "(NEVER attach lyrics to rests, chord secondary notes, or tied continuation notes!). "
        "Set syllabic ('single'|'begin'|'middle'|'end'), preserve cross-bar/cross-system hyphens, emit melisma extend "
        "('start'|'stop') when a syllable sustains across slurred/tied notes, elision parts[] if two syllables share one note, "
        "and separate number=1,2,... top-to-bottom for stacked verses or bilingual translations on the exact same aligned note. "
        "ALWAYS include explicit 'beams' on vocal eighth/16th notes matching printed syllabic flags vs melisma beams.\n"
        if is_vocal_job(job)
        else "LYRICS CHECK: If sung lyrics appear below/above the staff on Image 1, transcribe every syllable into event.lyrics[] aligned to its exact singing note (never in directions/words).\n"
    )

    perc_note = (
        ""
        if is_drum_kit_job(job)
        else (
            "PERCUSSION & SPECIAL NOTEHEADS TRACK: Inspect EVERY notehead shape closely on Image 1! "
            "For unpitched percussion omit 'pitch'/'accidental' and set 'unpitched_display' (1-line: 'E4' on line, 'F4'/'D4' above/below; "
            "5-line drum/multi-percussion: exact visual treble-clef staff position 'F4'..'A5'). "
            "Set 'notehead' whenever non-oval: 'x', 'circle-x', 'diamond', 'triangle', 'inverted triangle', 'slash', 'square', "
            "'cross', 'circled', 'slashed', 'back slashed', 'left triangle', 'cluster', 'circle dot', or 'normal'; "
            "set 'notehead_filled': true|false when hollow vs solid differs from standard, and 'notehead_parentheses': true for ghost notes (x)/(o).\n"
            if is_percussion_job(job)
            else "NOTEHEAD CHECK: If any note has a non-standard notehead (e.g., 'diamond' harmonic, 'x' spoken/dead note, 'slash' rhythm, 'triangle', 'circle-x'), record its exact 'notehead' (and 'notehead_filled'/'notehead_parentheses' if applicable).\n"
        )
    )

    dynamic_addenda = build_track_and_band_prompt_addenda(job)

    tremolo_alert = ""
    if m_density:
        ftrem_ms = [f"M{gm}" for gm in gm_list if int((m_density.get(gm) or {}).get("det_ftrem_count") or 0) >= 1]
        btrem_ms = [f"M{gm}" for gm in gm_list if int((m_density.get(gm) or {}).get("det_btrem_count") or 0) >= 1]
        if ftrem_ms:
            tremolo_alert += (
                f"TWO-NOTE TREMOLO ALERT (Step 4a detected fTrem in {', '.join(ftrem_ms)}): "
                "When tremolo beams sit BETWEEN two alternating notes/chords, write BOTH notes/chords at their printed full notehead type "
                "(e.g. 'whole' for a full 4/4 bar) with tremolo:3, tremolo_type:'start' on the 1st and tremolo:3, tremolo_type:'stop' on the 2nd "
                "(duration is auto-halved 2:1). NEVER split a two-note alternating tremolo into two separate single-note tremolos!\n"
            )
        if btrem_ms:
            tremolo_alert += (
                f"TREMOLO CHECK (Step 4a detected tremolo bars in {', '.join(btrem_ms)} — Copista often confuses piano two-chord alternating tremolos with single-note bTrem!): "
                "Inspect Image 1 closely: if tremolo bars sit BETWEEN two alternating notes/chords, emit BOTH at their printed full-span notehead type "
                "(e.g. two 'half' chords for 2 beats) with tremolo:3, tremolo_type:'start' on the 1st and tremolo_type:'stop' on the 2nd (auto-halved 2:1); "
                "ONLY use tremolo_type:'single' when slashes cut across a single standalone stem.\n"
            )

    return (
        f"{img_note}\n"
        f"{trust_note}"
        f"{vocal_note}"
        f"{perc_note}"
        f"{dynamic_addenda}"
        f"{tremolo_alert}"
        f"Transcribe EXACTLY measures {gm_list} in order using the 5-Layer Systematic Scan.\n"
        f"Check carefully: (1) repeat barlines (:||, ||:) and double bars on left/right edges, "
        f"(2) exact beat arithmetic in every voice, (3) standalone flags vs beamed groups (NEVER beam across rests!), "
        f"(4) separate slurs for each distinct visual arc (NEVER merge two arcs or confuse slurs with ties across rests!).\n"
        f"Keep JSON compact (omit null/empty optional fields).\n\n"
        f"Context & 4a Copista Anchors:\n"
        f"{json.dumps(ctx, ensure_ascii=False)}"
    )


def _measure_beat_error(m_obj: dict[str, Any], fallback_ts: str | None) -> float:
    """Return total absolute beat error across voices (0.0 means exact beat conservation)."""
    if m_obj.get("unmeasured"):
        return 0.0
    ts = parse_time_sig(m_obj.get("time_sig") or fallback_ts)
    if ts is None:
        return 0.0
    expected_q = ts[2]
    voices = m_obj.get("voices") or []
    if not voices:
        return float(expected_q)
    err = 0.0
    for v in voices:
        evs = v.get("events") or []
        if len(evs) == 1 and str(evs[0].get("kind") or "").lower() == "measure_rest":
            continue
        actual_q = sum((event_quarters(e) for e in evs), 0)
        err += abs(float(actual_q - expected_q))
    return err


def stitch_unit_measures(
    job: Step4UnitJob,
    win_calls: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Merge overlapping window reads (and per-staff fine-grained focus sub-windows) into one ordered measure list."""
    candidates_by_m: dict[int, list[tuple[bool, float, dict[str, Any], int | None]]] = {}
    for wc in win_calls:
        entry_ts = (wc.get("entry_state") or {}).get("time_sig")
        active_ts = entry_ts
        f_staff = wc.get("focus_staff")
        f_staff_int = int(f_staff) if f_staff is not None else None
        for m in wc.get("measures") or []:
            gm = int(m.get("global_m") or 0)
            if gm <= 0:
                continue
            if m.get("time_sig"):
                active_ts = str(m["time_sig"])
            is_ov = bool(m.get("_is_overlap", False))
            berr = _measure_beat_error(m, active_ts)
            mc = dict(m)
            mc.pop("_is_overlap", None)
            if not mc.get("time_sig") and active_ts:
                mc["time_sig"] = active_ts
            candidates_by_m.setdefault(gm, []).append((is_ov, berr, mc, f_staff_int))

    stitched: list[dict[str, Any]] = []
    for mi in range(len(job.measure_boxes)):
        gm = job.global_m_start + mi
        cands = candidates_by_m.get(gm) or []
        if not cands:
            stitched.append({
                "global_m": gm,
                "bar_in_system": mi + 1,
                "unmeasured": False,
                "time_sig": None,
                "right_barline": "regular",
                "attributes_changes": [],
                "header_directions": [],
                "voices": [{"voice": 1, "default_staff": 1, "owner": None, "events": [{"kind": "measure_rest", "staff": 1}]}],
                "vlm_notes": "MISSING_FROM_VLM_FALLBACK_REST",
            })
            continue
        # Prefer exact beats first, then non-overlap window, then richer event count
        def _rank(item: tuple[bool, float, dict[str, Any], int | None]) -> tuple[int, float, int, int]:
            is_ov, berr, mobj, _ = item
            exact_flag = 0 if berr < 1e-6 else 1
            n_evs = sum(len(v.get("events") or []) for v in (mobj.get("voices") or []))
            return (exact_flag, round(berr, 4), 1 if is_ov else 0, -n_evs)

        # If fine-grained per-staff focus sub-windows exist (e.g. S1 + S2 [+ S3]), merge them cleanly!
        focus_by_st: dict[int, list[tuple[bool, float, dict[str, Any], int | None]]] = {}
        for it in cands:
            if it[3] is not None:
                focus_by_st.setdefault(it[3], []).append(it)
        if len(focus_by_st) >= 2:
            parts_m = [min(st_cands, key=_rank)[2] for _, st_cands in sorted(focus_by_st.items())]
            merged = dict(parts_m[0])
            merged["voices"] = []
            merged["attributes_changes"] = []
            merged["header_directions"] = []
            merged["directions"] = []
            used_vids: set[int] = set()
            for st_idx_m, pm in zip(sorted(focus_by_st.keys()), parts_m):
                if not merged.get("time_sig") and pm.get("time_sig"):
                    merged["time_sig"] = pm["time_sig"]
                if pm.get("unmeasured"):
                    merged["unmeasured"] = True
                for ac in (pm.get("attributes_changes") or []):
                    if isinstance(ac, dict):
                        ac_c = dict(ac)
                        ac_c.setdefault("staff", st_idx_m)
                        merged["attributes_changes"].append(ac_c)
                for dk in ("header_directions", "directions"):
                    for dd in (pm.get(dk) or []):
                        if isinstance(dd, dict):
                            dd_c = dict(dd)
                            dd_c.setdefault("staff", st_idx_m)
                            merged[dk].append(dd_c)
                for v in (pm.get("voices") or []):
                    if not isinstance(v, dict):
                        continue
                    vc_copy = dict(v)
                    vc_copy["default_staff"] = int(vc_copy.get("default_staff") or st_idx_m)
                    vid = int(vc_copy.get("voice") or (1 if st_idx_m == 1 else 4 * (st_idx_m - 1) + 1))
                    while vid in used_vids:
                        vid += 1
                    used_vids.add(vid)
                    vc_copy["voice"] = vid
                    merged["voices"].append(vc_copy)
            merged["voices"].sort(key=lambda x: (int(x.get("default_staff") or 1), int(x.get("voice") or 1)))
            if not merged["directions"]:
                merged.pop("directions", None)
            best_m = merged
        else:
            best_m = min(cands, key=_rank)[2]
        best_m["global_m"] = gm
        best_m["bar_in_system"] = mi + 1
        stitched.append(best_m)

    return stitched


def _build_local_copista_measures(
    job: Step4UnitJob,
    u4a: dict[str, Any],
    seed_ts: str | None,
) -> list[dict[str, Any]]:
    """Build Step 4 measure objects directly from 4a local Copista anchors (used in 'eco' preset for 6-gate strips)."""
    out: list[dict[str, Any]] = []
    for mi, m4a in enumerate(u4a.get("measures") or []):
        gm = int(m4a.get("global_m") or (job.global_m_start + mi))
        ancs = m4a.get("anchors") or []
        if not ancs:
            voices = [{"voice": 1, "default_staff": 1, "owner": None, "events": [{"kind": "measure_rest", "staff": 1}]}]
        else:
            by_v: dict[int, list[dict[str, Any]]] = {}
            for a in ancs:
                vid = int(a.get("voice") or 1)
                ev: dict[str, Any] = {
                    "anchor_ref": a.get("anchor_id"),
                    "kind": a["kind"],
                    "type": a.get("type_draft") or "quarter",
                    "dots": int(a.get("dots") or 0),
                    "staff": int(a.get("staff") or 1),
                }
                if a["kind"] == "note":
                    ev["pitch"] = a.get("pitch_draft") or "C4"
                    if a.get("accidental_draft"):
                        ev["accidental"] = a["accidental_draft"]
                    if a.get("chord"):
                        ev["chord"] = True
                    if a.get("grace"):
                        ev["grace"] = True
                    if a.get("stem"):
                        ev["stem"] = a["stem"]
                    if a.get("ties_draft"):
                        ev["ties"] = list(a["ties_draft"])
                if a.get("tuplet_draft"):
                    ev["tuplet"] = dict(a["tuplet_draft"])
                by_v.setdefault(vid, []).append(ev)
            voices = [
                {"voice": vid, "default_staff": 1, "owner": None, "events": evs}
                for vid, evs in sorted(by_v.items())
            ]
        out.append({
            "global_m": gm,
            "bar_in_system": mi + 1,
            "unmeasured": False,
            "time_sig": seed_ts,
            "right_barline": "regular",
            "attributes_changes": [],
            "header_directions": [],
            "voices": voices,
            "vlm_notes": "ECO_LOCAL_COPISTA_FASTPATH",
        })
    return out


def _stack_batch_strip_images(
    strip_specs: list[dict[str, Any]],
    *,
    path_key: str,
    out_path: Path,
) -> bytes | None:
    """Vertically stack 2-4 single-staff strip PNGs with high-contrast STRIP A/B/C/D header banners."""
    from PIL import Image, ImageDraw, ImageFont

    loaded: list[tuple[dict[str, Any], Image.Image]] = []
    for sp in strip_specs:
        p_raw = str(sp.get(path_key) or "")
        if not p_raw:
            continue
        p = Path(p_raw)
        if not p.is_file():
            continue
        im = Image.open(p).convert("RGB")
        loaded.append((sp, im))
    if len(loaded) < len(strip_specs):
        return None

    header_h = 34
    gap_h = 6
    max_w = max(im.width for _, im in loaded)
    total_h = sum(header_h + im.height + gap_h for _, im in loaded) - gap_h
    canvas = Image.new("RGB", (max_w, max(1, total_h)), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font = None
    for fname in (
        "arialbd.ttf",
        "arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "DejaVuSans.ttf",
    ):
        try:
            font = ImageFont.truetype(fname, 18)
            break
        except Exception:
            continue
    if font is None:
        font = ImageFont.load_default()

    y = 0
    for idx, (sp, im) in enumerate(loaded):
        # Dark indigo header banner
        draw.rectangle([0, y, max_w - 1, y + header_h - 1], fill=(49, 46, 129))
        banner = (
            f"STRIP {sp['strip_id']}  |  {sp['unit_key']}  |  {sp['instrument_ascii']}  |  "
            f"clef={sp['clef']}  |  key={sp['key_fifths']}  |  bars M{sp['gm_start']}-M{sp['gm_end']}"
        )
        draw.text((12, y + 7), banner, fill=(255, 255, 255), font=font)
        y += header_h
        canvas.paste(im, (0, y))
        y += im.height
        if idx < len(loaded) - 1:
            draw.rectangle([0, y, max_w - 1, y + gap_h - 1], fill=(203, 213, 225))
            y += gap_h

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")
    return out_path.read_bytes()


def _build_multi_strip_batch_prompt(
    batch_entries: list[dict[str, Any]],
    *,
    dual_image: bool,
) -> str:
    """Build compact prompt for vertically stacked multi-strip reading in 'low' preset."""
    strips_ctx = []
    has_any_vocal = False
    for entry in batch_entries:
        job: Step4UnitJob = entry["job"]
        if is_vocal_job(job):
            has_any_vocal = True
        win_meta = entry["win_meta"]
        m_anchors = entry["m_anchors"]
        entry_state = entry["entry_state"]
        staves_matched = entry["staves_matched"]
        gm_list = list(range(int(win_meta["global_m_start"]), int(win_meta["global_m_end"]) + 1))
        bar_nums_in_sys = [gm - job.global_m_start + 1 for gm in gm_list]

        draft_by_m: dict[str, list[dict[str, Any]]] = {}
        for gm in gm_list:
            ancs = m_anchors.get(gm) or []
            compact = []
            for a in ancs:
                item: dict[str, Any] = {
                    "id": a["anchor_id"],
                    "k": a["kind"][0],
                    "st": a["staff"],
                    "v": a["voice"],
                    "t": a["type_draft"],
                }
                if a.get("pitch_draft"):
                    item["p"] = a["pitch_draft"]
                if a.get("dots_draft"):
                    item["d"] = a["dots_draft"]
                if a.get("accidental_draft"):
                    item["acc"] = a["accidental_draft"]
                if a.get("chord"):
                    item["ch"] = True
                if a.get("grace"):
                    item["gr"] = True
                if a.get("tuplet_draft"):
                    item["tup"] = a["tuplet_draft"]
                compact.append(item)
            draft_by_m[f"M{gm}"] = compact

        ts_priors = [
            ts for ts in job.time_signatures_prior
            if int(ts.get("bar_in_system") or 0) in bar_nums_in_sys
        ]
        strips_ctx.append({
            "strip_id": entry["strip_id"],
            "unit_key": job.unit_key,
            "instrument": job.canonical_instrument or job.label_zh,
            "measures_to_read": gm_list,
            "staves": [
                {
                    "staff": st.staff_local_idx,
                    "clef": next(
                        (s.get("detected_clef") for s in (staves_matched or []) if s.get("staff_local_idx") == st.staff_local_idx and s.get("detected_clef")),
                        st.clef,
                    ),
                    "key_fifths": st.key_fifths,
                }
                for st in job.staves
            ],
            "entry_state": entry_state,
            "step2_time_sig_priors": ts_priors,
            "copista_4a_draft": draft_by_m,
        })

    img_note = (
        "Attached: Image 1 stacks multiple independent single-staff engraved strips vertically, each labeled with a dark "
        "banner 'STRIP A', 'STRIP B', etc. Image 2 stacks the matching Copista-28m anchor overlays in the exact same order."
        if dual_image
        else "Attached: Vertically stacked independent single-staff strips labeled 'STRIP A', 'STRIP B', etc. with anchor overlays."
    )
    vocal_note = (
        "For any vocal strip with sung lyrics printed below/above the staff, transcribe every syllable into event.lyrics[] "
        "aligned to its exact singing note.\n"
        if has_any_vocal
        else ""
    )
    return (
        f"{img_note}\n"
        f"{vocal_note}"
        f"MULTI-STRIP BATCH MODE: Read EVERY strip independently in order (NEVER mix notes, clefs, or lyrics across strips!).\n"
        f"Verify exact beat arithmetic in every measure of every strip.\n"
        f"Return STRICTLY valid compact JSON with top-level key 'strips' containing one object per strip:\n"
        f'{{"strips": [{{"strip_id": "A", "unit_key": "...", "measures": [...], "exit_state": {{...}}}}, ...]}}\n'
        f"Each strip's 'measures' array MUST follow the exact Step 4 measure JSON schema (omit null/empty optional fields).\n\n"
        f"Strips Context & 4a Copista Anchors:\n"
        f"{json.dumps(strips_ctx, ensure_ascii=False)}"
    )


def run_step4b(
    run_dir: Path | str,
    jobs: list[Step4UnitJob],
    step4a_doc: dict[str, Any],
    *,
    dual_image: bool = True,
    model_override: str | None = None,
    enable_thinking: bool | None = None,
    trust_mode: str = "vlm_first",
    density_routing: bool = False,
    relaxed_density_tier: bool = False,
    batch_simple_strips: bool = False,
    eco_local_fastpath: bool = False,
    dense_slot: dict[str, Any] | None = None,
    simple_slot: dict[str, Any] | None = None,
    dense_1staff_effort: str = "low",
    dense_multistaff_effort: str = "medium",
    max_workers: int = 4,
    force: bool = False,
    progress_cb: Any = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run Step 4b VLM window reading with per-window checkpointing, optional 3-tier density routing, and cross-unit concurrency."""
    t0 = time.perf_counter()
    rd = Path(run_dir)
    step4_dir = rd / "step4_omr"
    step4_dir.mkdir(parents=True, exist_ok=True)
    out_path = step4_dir / "step4b_vlm_raw.json"

    layout_run_id = jobs[0].layout_run_id if jobs else ""
    skill_prompt = load_skill_prompt()

    s4a_by_unit: dict[str, dict[str, Any]] = {
        str(u["unit_key"]): u for u in (step4a_doc.get("units") or []) if u.get("unit_key")
    }

    existing = None if force else load_json_if_exists(out_path)
    cached_wins: dict[str, dict[str, Any]] = {}
    if (
        isinstance(existing, dict)
        and existing.get("schema_version") == "step4b_v2"
        and existing.get("layout_run_id") == layout_run_id
    ):
        for wc in existing.get("window_calls") or []:
            k = f"{wc.get('unit_key')}::{wc.get('window_file')}"
            if wc.get("measures"):
                cached_wins[k] = wc

    # Precompute page-level opening time_sig fallback for each track so units can run concurrently without losing meter
    page_default_ts: dict[tuple[str, int], str | None] = {}
    last_known_ts: dict[str, str | None] = {}
    for j in jobs:
        tk = "|".join(j.track_ids) or j.unit_key
        if (tk, j.page_no) not in page_default_ts:
            found = None
            for tsp in j.time_signatures_prior:
                if int(tsp.get("bar_in_system") or 0) == 1 and tsp.get("value"):
                    found = str(tsp["value"])
                    break
            if not found and j.time_signatures_prior:
                found = str(j.time_signatures_prior[0].get("value") or "") or None
            page_default_ts[(tk, j.page_no)] = found or last_known_ts.get(tk)
            if page_default_ts[(tk, j.page_no)]:
                last_known_ts[tk] = page_default_ts[(tk, j.page_no)]

    def _empty_tier_bucket() -> dict[str, Any]:
        return {
            "units": 0,
            "api_calls": 0,
            "windows_reused": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "total_tokens": 0,
            "models": [],
        }

    lock = threading.Lock()
    counters: dict[str, Any] = {
        "api_calls": 0,
        "reused_wins": 0,
        "skip_units": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "total_tokens": 0,
        "model_used": model_override or (dense_slot or {}).get("model") or "",
        "by_tier": {
            "skip": _empty_tier_bucket(),
            "local": _empty_tier_bucket(),
            "simple": _empty_tier_bucket(),
            "dense": _empty_tier_bucket(),
        },
        "low_batch_calls": 0,
        "low_batch_units_ok": 0,
        "low_batch_fallbacks": 0,
    }
    results_by_ukey: dict[str, tuple[list[dict[str, Any]], dict[str, Any]]] = {}

    def _effective_rec_tier(job: Step4UnitJob, u4a: dict[str, Any]) -> str:
        if relaxed_density_tier:
            ms = list(u4a.get("measures") or [])
            density_by_m = {int(m.get("global_m") or idx): (m.get("density") or {}) for idx, m in enumerate(ms, start=1)}
            t_low, _ = classify_unit_density_tier(job, density_by_m, relaxed=True)
            return t_low
        return str(u4a.get("recommended_tier") or "dense").strip().lower()

    def _resolve_unit_slot(job: Step4UnitJob, u4a: dict[str, Any]) -> tuple[str, str | None, bool | None, str]:
        rec_tier = _effective_rec_tier(job, u4a)
        if density_routing:
            if rec_tier == "skip":
                return "skip", None, False, "balanced"
            if rec_tier == "simple" and simple_slot:
                return (
                    "simple",
                    (simple_slot.get("model") or "").strip() or model_override,
                    bool(simple_slot.get("enable_thinking", False)),
                    str(simple_slot.get("trust_mode") or "balanced"),
                )
            d_slot = dense_slot or {}
            return (
                "dense",
                (d_slot.get("model") or "").strip() or model_override,
                bool(d_slot.get("enable_thinking", True)) if "enable_thinking" in d_slot else enable_thinking,
                str(d_slot.get("trust_mode") or trust_mode or "vlm_first"),
            )
        return "dense", model_override, enable_thinking, trust_mode

    def _process_unit(job: Step4UnitJob) -> None:
        track_key = "|".join(job.track_ids) or job.unit_key
        u4a = s4a_by_unit.get(job.unit_key) or {}
        m_anchors: dict[int, list[dict[str, Any]]] = {
            int(m["global_m"]): list(m.get("anchors") or [])
            for m in (u4a.get("measures") or [])
        }

        seed_ts = page_default_ts.get((track_key, job.page_no))
        cur_state = _initial_entry_state(
            job,
            {"time_sig": seed_ts} if seed_ts else None,
            is_new_page=True,
            staves_matched=u4a.get("staves_matched"),
        )

        unit_tier, unit_model, unit_thinking, unit_trust = _resolve_unit_slot(job, u4a)

        if eco_local_fastpath and unit_tier != "skip":
            local_ok = bool(u4a.get("eco_local_eligible")) if "eco_local_eligible" in u4a else check_strict_local_fastpath(job, u4a.get("measures") or [])
            if local_ok:
                local_ms = _build_local_copista_measures(job, u4a, cur_state.get("time_sig"))
                with lock:
                    counters["by_tier"]["local"]["units"] += 1
                    results_by_ukey[job.unit_key] = (
                        [],
                        {
                            "unit_key": job.unit_key,
                            "page_no": job.page_no,
                            "system_idx": job.system_idx,
                            "unit_idx": job.unit_idx,
                            "track_ids": job.track_ids,
                            "n_staves": job.n_staves,
                            "is_unpitched": job.is_unpitched,
                            "tier": "local",
                            "trust_mode": "balanced",
                            "model": "local_copista",
                            "measures": local_ms,
                        },
                    )
                return

        unit_effort: str | None = None
        if unit_thinking:
            if unit_tier == "dense":
                unit_effort = dense_1staff_effort if (job.n_staves == 1 and not job.is_grand) else dense_multistaff_effort
            else:
                unit_effort = "low"

        if u4a.get("draft_mode") == "skipped_all_rest" or (density_routing and unit_tier == "skip"):
            stitched_ms = []
            for mi in range(len(job.measure_boxes)):
                gm = job.global_m_start + mi
                stitched_ms.append({
                    "global_m": gm,
                    "bar_in_system": mi + 1,
                    "unmeasured": False,
                    "time_sig": cur_state.get("time_sig"),
                    "right_barline": "regular",
                    "attributes_changes": [],
                    "header_directions": [],
                    "voices": [
                        {
                            "voice": (st.staff_local_idx - 1) * 4 + 1,
                            "default_staff": st.staff_local_idx,
                            "owner": None,
                            "events": [{"kind": "measure_rest", "staff": st.staff_local_idx}],
                        }
                        for st in job.staves
                    ],
                    "vlm_notes": "SKIPPED_DENSITY_ZERO" if unit_tier == "skip" else "SKIPPED_ALL_REST",
                })
            with lock:
                counters["skip_units"] += 1
                counters["by_tier"]["skip"]["units"] += 1
                results_by_ukey[job.unit_key] = (
                    [],
                    {
                        "unit_key": job.unit_key,
                        "page_no": job.page_no,
                        "system_idx": job.system_idx,
                        "unit_idx": job.unit_idx,
                        "track_ids": job.track_ids,
                        "n_staves": job.n_staves,
                        "is_unpitched": job.is_unpitched,
                        "tier": "skip",
                        "trust_mode": "balanced",
                        "model": "local_skip",
                        "measures": stitched_ms,
                    },
                )
            return

        rw_list = list(u4a.get("reading_windows") or [])
        if rw_list:
            win_iter = [
                {
                    "file": rw["window_file"],
                    "resolved_path": rw["zoom_clean_path"],
                    "anchored_path": rw["anchored_path"],
                    "global_m_start": rw["global_m_start"],
                    "global_m_end": rw["global_m_end"],
                    "has_clef_key_reminder": rw.get("has_clef_key_reminder", False),
                    "clef_key_may_changed": False,
                    "measures_in_window": rw.get("measures_in_window") or [],
                }
                for rw in rw_list
            ]
        else:
            anch_by_win = {
                str(aw["window_file"]): str(aw["anchored_path"])
                for aw in (u4a.get("anchored_windows") or [])
            }
            win_iter = [
                dict(w, anchored_path=anch_by_win.get(str(w.get("file") or ""), ""))
                for w in job.windows
            ]

        unit_win_calls: list[dict[str, Any]] = []
        actual_unit_model = unit_model or counters["model_used"]

        for win_meta in win_iter:
            wf = str(win_meta.get("file") or "")
            cache_k = f"{job.unit_key}::{wf}"

            with lock:
                cached = cached_wins.get(cache_k)
            if cached is not None and (
                not density_routing
                or (
                    cached.get("tier") == unit_tier
                    and (not unit_model or cached.get("model") == unit_model)
                )
            ):
                unit_win_calls.append(cached)
                actual_unit_model = cached.get("model") or actual_unit_model
                with lock:
                    counters["reused_wins"] += 1
                    counters["by_tier"][unit_tier]["windows_reused"] += 1
                if cached.get("exit_state"):
                    cur_state = cached["exit_state"]
                continue

            win_path = Path(win_meta["resolved_path"])
            anch_path = Path(win_meta.get("anchored_path") or "")

            imgs: list[tuple[bytes, str]] = []
            if dual_image:
                if win_path.exists():
                    imgs.append((win_path.read_bytes(), "image/png"))
                if anch_path.exists():
                    imgs.append((anch_path.read_bytes(), "image/png"))
            else:
                if anch_path.exists():
                    imgs.append((anch_path.read_bytes(), "image/png"))
                elif win_path.exists():
                    imgs.append((win_path.read_bytes(), "image/png"))

            if not imgs:
                raise FileNotFoundError(f"No window image found for {job.unit_key} / {wf}")

            m_density_u = {
                int(m["global_m"]): (m.get("density") or {})
                for m in (u4a.get("measures") or [])
                if m.get("global_m") is not None
            }
            user_prompt = _build_window_prompt(
                job,
                win_meta,
                m_anchors,
                cur_state,
                dual_image=(len(imgs) >= 2),
                staves_matched=u4a.get("staves_matched"),
                trust_mode=unit_trust,
                m_density=m_density_u,
            )
            if unit_thinking:
                user_prompt = (
                    "REASONING BUDGET: Keep internal reasoning focused and concise (verify barlines/repeats, meter, "
                    "beat arithmetic, grace notes, and slurs once without repeating), then output compact valid JSON immediately.\n\n"
                    + user_prompt
                )

            parsed: dict[str, Any] | None = None
            last_resp: dict[str, Any] = {}
            last_err: Exception | None = None
            for attempt in range(2):
                req_prompt = user_prompt if attempt == 0 else (
                    user_prompt + "\n\nIMPORTANT: Your previous response was truncated or invalid JSON. "
                    "Keep reasoning very brief (< 1500 tokens) and output strictly valid compact JSON only."
                )
                req_max_tok = (32768 if unit_thinking else 12000) if attempt == 0 else (48000 if unit_thinking else 16000)
                resp = call_vision_with_override(
                    imgs,
                    req_prompt,
                    system_prompt=skill_prompt,
                    model_override=unit_model,
                    enable_thinking_override=unit_thinking,
                    thinking_effort=unit_effort,
                    max_tokens=req_max_tok,
                    temperature=0.1,
                    json_mode=True,
                )
                last_resp = resp
                usage = resp.get("usage") or {}
                p_t = int(usage.get("prompt_tokens") or 0)
                c_t = int(usage.get("completion_tokens") or 0)
                tot_t = int(usage.get("total_tokens") or (p_t + c_t))
                r_t = max(0, tot_t - p_t - c_t)
                resp_model = resp.get("model") or unit_model or counters["model_used"]
                actual_unit_model = resp_model
                with lock:
                    counters["api_calls"] += 1
                    counters["model_used"] = resp_model
                    counters["prompt_tokens"] += p_t
                    counters["completion_tokens"] += c_t
                    counters["reasoning_tokens"] += r_t
                    counters["total_tokens"] += tot_t
                    tb = counters["by_tier"][unit_tier]
                    tb["api_calls"] += 1
                    tb["prompt_tokens"] += p_t
                    tb["completion_tokens"] += c_t
                    tb["reasoning_tokens"] += r_t
                    tb["total_tokens"] += tot_t
                    if resp_model and resp_model not in tb["models"]:
                        tb["models"].append(resp_model)

                try:
                    parsed = extract_json_object(resp["text"])
                    if isinstance(parsed.get("measures"), list) and parsed["measures"]:
                        break
                    raise ValueError("Missing non-empty 'measures' list in VLM JSON")
                except Exception as exc:
                    last_err = exc
                    parsed = None

            if parsed is None:
                raise RuntimeError(f"Step 4b VLM JSON parse failed for {job.unit_key}/{wf}: {last_err}")

            ov_by_gm = {
                int(mw["global_m"]): bool(mw.get("is_overlap_left") or mw.get("is_overlap_right"))
                for mw in (win_meta.get("measures_in_window") or [])
            }
            out_ms: list[dict[str, Any]] = []
            for m_obj in parsed.get("measures") or []:
                if not isinstance(m_obj, dict):
                    continue
                gm = int(m_obj.get("global_m") or 0)
                mc = dict(m_obj)
                mc["_is_overlap"] = ov_by_gm.get(gm, False)
                out_ms.append(mc)

            exit_state = parsed.get("exit_state") if isinstance(parsed.get("exit_state"), dict) else cur_state
            u_use = last_resp.get("usage") or {}
            p_u = int(u_use.get("prompt_tokens") or 0)
            c_u = int(u_use.get("completion_tokens") or 0)
            t_u = int(u_use.get("total_tokens") or (p_u + c_u))
            wc = {
                "unit_key": job.unit_key,
                "window_file": wf,
                "global_m_start": int(win_meta.get("global_m_start") or 0),
                "global_m_end": int(win_meta.get("global_m_end") or 0),
                "dual_image": len(imgs) >= 2,
                "tier": unit_tier,
                "enable_thinking": bool(unit_thinking),
                "entry_state": cur_state,
                "exit_state": exit_state,
                "measures": out_ms,
                "model": last_resp.get("model", actual_unit_model),
                "trust_mode": unit_trust,
                "truncated": bool(last_resp.get("truncated", False)),
                "reasoning": last_resp.get("reasoning") or "",
                "reasoning_tokens": max(0, t_u - p_u - c_u),
                "usage": u_use,
                "elapsed_sec": last_resp.get("elapsed_sec", 0.0),
            }
            unit_win_calls.append(wc)
            cur_state = exit_state

            with lock:
                cached_wins[cache_k] = wc
                atomic_write_json(
                    out_path,
                    {
                        "schema_version": "step4b_v2",
                        "layout_run_id": layout_run_id,
                        "model": counters["model_used"],
                        "density_routing": density_routing,
                        "dual_image": dual_image,
                        "window_calls": list(cached_wins.values()),
                        "units": [results_by_ukey[j.unit_key][1] for j in jobs if j.unit_key in results_by_ukey],
                    },
                )

        stitched_ms = stitch_unit_measures(job, unit_win_calls)
        with lock:
            counters["by_tier"][unit_tier]["units"] += 1
            results_by_ukey[job.unit_key] = (
                unit_win_calls,
                {
                    "unit_key": job.unit_key,
                    "page_no": job.page_no,
                    "system_idx": job.system_idx,
                    "unit_idx": job.unit_idx,
                    "track_ids": job.track_ids,
                    "n_staves": job.n_staves,
                    "is_unpitched": job.is_unpitched,
                    "tier": unit_tier,
                    "trust_mode": unit_trust,
                    "model": actual_unit_model,
                    "measures": stitched_ms,
                },
            )

    def _process_low_batch(batch_idx: int, batch_jobs: list[Step4UnitJob]) -> None:
        """Read 2-4 simple single-staff strips in ONE vertically stacked VLM call, with automatic per-strip fallback."""
        s_model = ((simple_slot or {}).get("model") or "").strip() or model_override
        s_thinking = bool((simple_slot or {}).get("enable_thinking", False))
        s_trust = str((simple_slot or {}).get("trust_mode") or "balanced")

        batch_entries: list[dict[str, Any]] = []
        all_cached = True
        for i_b, bj in enumerate(batch_jobs):
            u4a = s4a_by_unit.get(bj.unit_key) or {}
            rw_list = list(u4a.get("reading_windows") or [])
            if rw_list:
                rw = rw_list[0]
                win_meta = {
                    "file": rw["window_file"],
                    "resolved_path": rw["zoom_clean_path"],
                    "anchored_path": rw["anchored_path"],
                    "global_m_start": rw["global_m_start"],
                    "global_m_end": rw["global_m_end"],
                }
            elif bj.windows:
                anch_by_win = {str(aw["window_file"]): str(aw["anchored_path"]) for aw in (u4a.get("anchored_windows") or [])}
                win_meta = dict(bj.windows[0], anchored_path=anch_by_win.get(str(bj.windows[0].get("file") or ""), ""))
            else:
                all_cached = False
                batch_entries = []
                break

            wf = str(win_meta.get("file") or "")
            cache_k = f"{bj.unit_key}::{wf}"
            with lock:
                c_hit = cached_wins.get(cache_k)
            if c_hit is None or c_hit.get("tier") != "simple" or (s_model and c_hit.get("model") != s_model):
                all_cached = False

            tk = "|".join(bj.track_ids) or bj.unit_key
            seed_ts = page_default_ts.get((tk, bj.page_no))
            e_state = _initial_entry_state(
                bj,
                {"time_sig": seed_ts} if seed_ts else None,
                is_new_page=True,
                staves_matched=u4a.get("staves_matched"),
            )
            m_anchors = {int(m["global_m"]): list(m.get("anchors") or []) for m in (u4a.get("measures") or [])}
            st_m = u4a.get("staves_matched") or []
            det_clef = next((s.get("detected_clef") for s in st_m if s.get("detected_clef")), None)
            clef_s = str(det_clef or (bj.staves[0].clef if bj.staves else "G2"))
            kf_i = int(bj.staves[0].key_fifths if bj.staves else 0)
            inst_ascii = re.sub(r"[^\x20-\x7e]+", "", str(bj.canonical_instrument or bj.unit_key)).strip() or bj.unit_key

            batch_entries.append({
                "strip_id": chr(ord("A") + i_b),
                "job": bj,
                "u4a": u4a,
                "win_meta": win_meta,
                "cache_k": cache_k,
                "entry_state": e_state,
                "m_anchors": m_anchors,
                "staves_matched": st_m,
                "unit_key": bj.unit_key,
                "instrument_ascii": inst_ascii,
                "clef": clef_s,
                "key_fifths": kf_i,
                "gm_start": int(win_meta["global_m_start"]),
                "gm_end": int(win_meta["global_m_end"]),
                "resolved_path": win_meta["resolved_path"],
                "anchored_path": win_meta["anchored_path"],
            })

        # If all strips are already cached or batch setup failed, delegate to normal _process_unit
        if not batch_entries or all_cached:
            for bj in batch_jobs:
                _process_unit(bj)
            return

        batch_dir = step4_dir / "low_batches"
        b_tag = f"p{batch_jobs[0].page_no:03d}_s{batch_jobs[0].system_idx:02d}_b{batch_idx:02d}"
        imgs: list[tuple[bytes, str]] = []
        if dual_image:
            b_clean = _stack_batch_strip_images(batch_entries, path_key="resolved_path", out_path=batch_dir / f"{b_tag}_clean.png")
            b_anch = _stack_batch_strip_images(batch_entries, path_key="anchored_path", out_path=batch_dir / f"{b_tag}_anch.png")
            if b_clean:
                imgs.append((b_clean, "image/png"))
            if b_anch:
                imgs.append((b_anch, "image/png"))
        else:
            b_anch = _stack_batch_strip_images(batch_entries, path_key="anchored_path", out_path=batch_dir / f"{b_tag}_anch.png")
            if b_anch:
                imgs.append((b_anch, "image/png"))
            else:
                b_clean = _stack_batch_strip_images(batch_entries, path_key="resolved_path", out_path=batch_dir / f"{b_tag}_clean.png")
                if b_clean:
                    imgs.append((b_clean, "image/png"))

        if not imgs:
            for bj in batch_jobs:
                _process_unit(bj)
            return

        prompt = _build_multi_strip_batch_prompt(batch_entries, dual_image=(len(imgs) >= 2))
        parsed_strips: dict[str, dict[str, Any]] = {}
        resp_model = s_model or counters["model_used"]
        resp_elapsed = 0.0
        resp_usage: dict[str, Any] = {}

        try:
            resp = call_vision_with_override(
                imgs,
                prompt,
                system_prompt=skill_prompt,
                model_override=s_model,
                enable_thinking_override=s_thinking,
                thinking_effort="low" if s_thinking else None,
                max_tokens=16384,
                temperature=0.1,
                json_mode=True,
            )
            resp_model = resp.get("model") or resp_model
            resp_elapsed = float(resp.get("elapsed_sec") or 0.0)
            resp_usage = resp.get("usage") or {}
            pt = int(resp_usage.get("prompt_tokens") or 0)
            ct = int(resp_usage.get("completion_tokens") or 0)
            tt = int(resp_usage.get("total_tokens") or (pt + ct))
            rt = max(0, tt - pt - ct)
            with lock:
                counters["api_calls"] += 1
                counters["low_batch_calls"] += 1
                counters["prompt_tokens"] += pt
                counters["completion_tokens"] += ct
                counters["reasoning_tokens"] += rt
                counters["total_tokens"] += tt
                tb = counters["by_tier"]["simple"]
                tb["api_calls"] += 1
                tb["prompt_tokens"] += pt
                tb["completion_tokens"] += ct
                tb["reasoning_tokens"] += rt
                tb["total_tokens"] += tt
                if resp_model and resp_model not in tb["models"]:
                    tb["models"].append(resp_model)
                if not counters["model_used"]:
                    counters["model_used"] = resp_model

            parsed = extract_json_object(resp["text"])
            raw_list = parsed.get("strips") if isinstance(parsed.get("strips"), list) else []
            for s_obj in raw_list:
                if not isinstance(s_obj, dict):
                    continue
                uk = str(s_obj.get("unit_key") or "").strip()
                sid = str(s_obj.get("strip_id") or "").strip().upper()
                if uk:
                    parsed_strips[uk] = s_obj
                if sid:
                    parsed_strips[f"ID::{sid}"] = s_obj
        except Exception:
            parsed_strips = {}

        # Validate each strip independently at $0; accept clean ones and fall back to single-strip for any bad one
        failed_jobs: list[Step4UnitJob] = []
        for entry in batch_entries:
            bj: Step4UnitJob = entry["job"]
            s_obj = parsed_strips.get(bj.unit_key) or parsed_strips.get(f"ID::{entry['strip_id']}")
            ms_raw = s_obj.get("measures") if isinstance(s_obj, dict) and isinstance(s_obj.get("measures"), list) else []
            exp_gms = set(range(entry["gm_start"], entry["gm_end"] + 1))
            got_gms = {int(m.get("global_m") or 0) for m in ms_raw if isinstance(m, dict)}
            if not ms_raw or not exp_gms.issubset(got_gms):
                failed_jobs.append(bj)
                continue

            # Zero-cost beat check on every measure in this strip
            cur_ts = (entry["entry_state"] or {}).get("time_sig")
            beat_ok = True
            for m in ms_raw:
                if not isinstance(m, dict):
                    beat_ok = False
                    break
                cur_ts = str(m.get("time_sig") or "").strip() or cur_ts
                if _measure_beat_error(m, cur_ts) > 0.01:
                    beat_ok = False
                    break
            if not beat_ok:
                failed_jobs.append(bj)
                continue

            win_rec = {
                "unit_key": bj.unit_key,
                "window_file": str(entry["win_meta"].get("file") or ""),
                "global_m_start": entry["gm_start"],
                "global_m_end": entry["gm_end"],
                "tier": "simple",
                "trust_mode": s_trust,
                "model": resp_model,
                "batched_multi_strip": True,
                "batch_id": b_tag,
                "batch_size": len(batch_entries),
                "entry_state": entry["entry_state"],
                "exit_state": s_obj.get("exit_state") if isinstance(s_obj.get("exit_state"), dict) else entry["entry_state"],
                "measures": ms_raw,
                "usage": {},
                "elapsed_sec": round(resp_elapsed / max(1, len(batch_entries)), 2),
            }
            stitched_ms = stitch_unit_measures(bj, [win_rec])
            with lock:
                cached_wins[entry["cache_k"]] = win_rec
                counters["low_batch_units_ok"] += 1
                counters["by_tier"]["simple"]["units"] += 1
                results_by_ukey[bj.unit_key] = (
                    [win_rec],
                    {
                        "unit_key": bj.unit_key,
                        "page_no": bj.page_no,
                        "system_idx": bj.system_idx,
                        "unit_idx": bj.unit_idx,
                        "track_ids": bj.track_ids,
                        "n_staves": bj.n_staves,
                        "is_unpitched": bj.is_unpitched,
                        "tier": "simple",
                        "trust_mode": s_trust,
                        "model": resp_model,
                        "batched_multi_strip": True,
                        "batch_id": b_tag,
                        "batch_size": len(batch_entries),
                        "measures": stitched_ms,
                    },
                )

        if failed_jobs:
            with lock:
                counters["low_batch_fallbacks"] += len(failed_jobs)
            for fj in failed_jobs:
                _process_unit(fj)

    low_batches: list[list[Step4UnitJob]] = []
    batched_keys: set[str] = set()
    if density_routing and batch_simple_strips:
        low_batches, batched_keys = plan_low_multi_strip_batches(
            jobs,
            s4a_by_unit,
            eco_local_fastpath=eco_local_fastpath,
        )

    single_jobs = [j for j in jobs if j.unit_key not in batched_keys]
    work_items: list[tuple[str, Any]] = (
        [("batch", (bi, bjobs)) for bi, bjobs in enumerate(low_batches)]
        + [("single", j) for j in single_jobs]
    )

    workers = max(1, min(int(max_workers), max(1, len(work_items))))
    total_units_4b = len(jobs)
    done_units_4b = 0

    def _run_item_and_emit(kind: str, payload: Any) -> None:
        nonlocal done_units_4b
        if kind == "batch":
            bi, bjobs = payload
            _process_low_batch(bi, bjobs)
            inc = len(bjobs)
            lbl = bjobs[-1].label_zh or bjobs[-1].canonical_instrument or bjobs[-1].unit_key
        else:
            _process_unit(payload)
            inc = 1
            lbl = payload.label_zh or payload.canonical_instrument or payload.unit_key
        with lock:
            done_units_4b += inc
            cur_done = done_units_4b
        if progress_cb is not None:
            try:
                progress_cb(cur_done, total_units_4b, lbl)
            except Exception:
                pass

    if workers <= 1:
        for kind, payload in work_items:
            _run_item_and_emit(kind, payload)
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_run_item_and_emit, kind, payload) for kind, payload in work_items]
            for fut in as_completed(futs):
                fut.result()

    all_window_calls = [wc for j in jobs for wc in results_by_ukey[j.unit_key][0]]
    stitched_units = [results_by_ukey[j.unit_key][1] for j in jobs]

    final_doc = {
        "schema_version": "step4b_v2",
        "layout_run_id": layout_run_id,
        "model": counters["model_used"],
        "density_routing": density_routing,
        "relaxed_density_tier": relaxed_density_tier,
        "batch_simple_strips": batch_simple_strips,
        "trust_mode": trust_mode,
        "dual_image": dual_image,
        "window_calls": list(cached_wins.values()),
        "units": stitched_units,
    }
    atomic_write_json(out_path, final_doc)

    elapsed = round(time.perf_counter() - t0, 2)
    stats = {
        "model": counters["model_used"],
        "density_routing": density_routing,
        "relaxed_density_tier": relaxed_density_tier,
        "batch_simple_strips": batch_simple_strips,
        "trust_mode": trust_mode,
        "dual_image": dual_image,
        "windows_total": len(all_window_calls),
        "skip_units": counters["skip_units"],
        "api_calls": counters["api_calls"],
        "low_batch_calls": counters["low_batch_calls"],
        "low_batch_units_ok": counters["low_batch_units_ok"],
        "low_batch_fallbacks": counters["low_batch_fallbacks"],
        "windows_reused": counters["reused_wins"],
        "prompt_tokens": counters["prompt_tokens"],
        "completion_tokens": counters["completion_tokens"],
        "reasoning_tokens": counters["reasoning_tokens"],
        "total_tokens": counters["total_tokens"],
        "by_tier": counters["by_tier"],
        "elapsed_sec": elapsed,
    }
    return final_doc, stats


def _measure_note_signature(m_obj: dict[str, Any]) -> list[tuple[int, str, str, int, bool, bool, str]]:
    """Compact normalized note signature per measure for cross-pass disagreement detection."""
    sig: list[tuple[int, str, str, int, bool, bool, str]] = []
    for v in m_obj.get("voices") or []:
        st = int(v.get("default_staff") or 1)
        for ev in v.get("events") or []:
            k = str(ev.get("kind") or "note").lower()
            if k != "note":
                continue
            p_or_u = str(ev.get("pitch") or ev.get("unpitched_display") or "").strip().upper()
            nh_raw = ev.get("notehead")
            nh = str(nh_raw.get("value") if isinstance(nh_raw, dict) else (nh_raw or "")).strip().lower()
            if nh == "normal":
                nh = ""
            sig.append((
                int(ev.get("staff") or st),
                p_or_u,
                str(ev.get("type") or "quarter").strip().lower(),
                int(ev.get("dots") or 0),
                bool(ev.get("chord")),
                bool(ev.get("grace")),
                nh,
            ))
    return sig


def _measure_lyrics_signature(m_obj: dict[str, Any]) -> list[tuple[int, int, str]]:
    """Compact normalized lyric signature (voice, primary_note_idx, text) for Pass 1 vs Pass 2 verification."""
    out: list[tuple[int, int, str]] = []
    for v in m_obj.get("voices") or []:
        vid = int(v.get("voice") or 1)
        n_idx = 0
        for ev in v.get("events") or []:
            k = str(ev.get("kind") or "note").lower()
            if k != "note" or ev.get("chord"):
                continue
            lyrs = ev.get("lyrics") or []
            if lyrs:
                parts_txt = []
                for lyr in lyrs:
                    if isinstance(lyr, str):
                        parts_txt.append(lyr.strip())
                    elif isinstance(lyr, dict):
                        parts_txt.append(f"{lyr.get('number', 1)}:{str(lyr.get('text') or '').strip()}")
                out.append((vid, n_idx, "|".join(parts_txt)))
            n_idx += 1
    return out


def _extract_crossbar_slur_edges(m_obj: dict[str, Any]) -> dict[int, dict[str, list[dict[str, Any]]]]:
    """Find slurs in a whole-strip measure that enter from the previous bar (unmatched stop)
    or leave into the next bar (unmatched start), keyed by voice id."""
    out: dict[int, dict[str, list[dict[str, Any]]]] = {}
    for v in m_obj.get("voices") or []:
        vid = int(v.get("voice") or 1)
        open_nums: dict[int, dict[str, Any]] = {}
        entering: list[dict[str, Any]] = []
        for ev in v.get("events") or []:
            if str(ev.get("kind") or "note").lower() != "note":
                continue
            for sl in ev.get("slurs") or []:
                if not isinstance(sl, dict):
                    continue
                st = str(sl.get("type") or "").strip().lower()
                sn = int(sl.get("number") or 1)
                if st == "stop":
                    if sn in open_nums:
                        open_nums.pop(sn, None)
                    else:
                        entering.append(dict(sl))
                elif st == "start":
                    open_nums[sn] = dict(sl)
        leaving = list(open_nums.values())
        if entering or leaving:
            out[vid] = {"entering": entering, "leaving": leaving}
    return out


def _is_crossbar_spanner_dir(d: Any) -> bool:
    if not isinstance(d, dict):
        return False
    dt = str(d.get("type") or "").strip().lower()
    if dt in ("wedge", "octave_shift", "octave-shift", "dashes", "pedal"):
        return True
    return any(k in d for k in ("wedge", "octave_shift", "octave-shift", "dashes", "pedal"))


def merge_strip_and_single_bar_measure(
    strip_m: dict[str, Any],
    single_m: dict[str, Any],
    active_ts_str: str | None,
) -> dict[str, Any]:
    """Fuse Pass 1 (whole-strip) and Pass 2 (single-bar 4x zoom) for 'max' precision mode:
    - Intra-bar details (notes, pitches, accidentals, rhythms, articulations) follow Pass 2 single-bar
      whenever Pass 2 is beat-exact or has <= Pass 1 beat error; otherwise keep Pass 1's voices.
    - Cross-bar continuity (barlines/repeats, time_sig, header_directions, cross-bar slurs, bar-edge spanners)
      follows Pass 1 whole-strip.
    - If Pass 1 and Pass 2 disagree on pitches/notes/rhythms, attach `_max_pass_disagreement` so 4c Ghost arbitrates."""
    import copy

    strip_err = _measure_beat_error(strip_m, active_ts_str)
    single_err = _measure_beat_error(single_m, active_ts_str)
    use_single = single_err <= strip_err + 1e-6

    merged = copy.deepcopy(single_m if use_single else strip_m)
    merged["global_m"] = int(strip_m.get("global_m") or single_m.get("global_m") or 0)
    merged["bar_in_system"] = int(strip_m.get("bar_in_system") or single_m.get("bar_in_system") or 1)

    # 1. Cross-bar structural & header continuity strictly follows Pass 1 whole-strip
    for key in ("left_barline", "right_barline", "repeat", "time_sig", "measure_repeat", "slash_notation", "multiple_rest"):
        if strip_m.get(key) is not None and not merged.get(key):
            merged[key] = copy.deepcopy(strip_m[key])
        elif key in ("left_barline", "right_barline", "repeat", "time_sig") and strip_m.get(key) is not None:
            merged[key] = copy.deepcopy(strip_m[key])
    if strip_m.get("harmonies") and not merged.get("harmonies"):
        merged["harmonies"] = copy.deepcopy(strip_m["harmonies"])

    strip_hdrs = [copy.deepcopy(h) for h in (strip_m.get("header_directions") or []) if isinstance(h, dict)]
    if strip_hdrs:
        existing_hdrs = list(merged.get("header_directions") or [])
        seen_json = {json.dumps(h, sort_keys=True, ensure_ascii=False) for h in strip_hdrs}
        for h in existing_hdrs:
            if isinstance(h, dict):
                hj = json.dumps(h, sort_keys=True, ensure_ascii=False)
                if hj not in seen_json:
                    strip_hdrs.append(h)
                    seen_json.add(hj)
        merged["header_directions"] = strip_hdrs

    # 2. If single-bar won intra-bar notes, graft any cross-bar slurs & bar-edge spanners from Pass 1
    if use_single:
        cb_slurs = _extract_crossbar_slur_edges(strip_m)
        if cb_slurs:
            cur_cb = _extract_crossbar_slur_edges(merged)
            for v in merged.get("voices") or []:
                vid = int(v.get("voice") or 1)
                if vid not in cb_slurs:
                    continue
                note_evs = [ev for ev in (v.get("events") or []) if str(ev.get("kind") or "note").lower() == "note"]
                if not note_evs:
                    continue
                need_enter = len(cb_slurs[vid]["entering"]) - len((cur_cb.get(vid) or {}).get("entering") or [])
                if need_enter > 0:
                    for sl in cb_slurs[vid]["entering"][:need_enter]:
                        note_evs[0].setdefault("slurs", []).insert(0, copy.deepcopy(sl))
                need_leave = len(cb_slurs[vid]["leaving"]) - len((cur_cb.get(vid) or {}).get("leaving") or [])
                if need_leave > 0:
                    for sl in cb_slurs[vid]["leaving"][:need_leave]:
                        note_evs[-1].setdefault("slurs", []).append(copy.deepcopy(sl))

        # Graft bar-edge spanners (wedge/octave_shift/dashes/pedal) from Pass 1 when absent on merged edges
        strip_v_by_id = {int(v.get("voice") or 1): v for v in (strip_m.get("voices") or [])}
        for v in merged.get("voices") or []:
            vid = int(v.get("voice") or 1)
            sv = strip_v_by_id.get(vid)
            if not sv:
                continue
            sevs = sv.get("events") or []
            mevs = v.get("events") or []
            if not sevs or not mevs:
                continue
            # Entering spanners on first event
            s_bef = [d for d in (sevs[0].get("directions_before") or []) if _is_crossbar_spanner_dir(d)]
            if s_bef:
                m_bef = list(mevs[0].get("directions_before") or [])
                m_bef_j = {json.dumps(d, sort_keys=True, ensure_ascii=False) for d in m_bef if isinstance(d, dict)}
                for d in s_bef:
                    dj = json.dumps(d, sort_keys=True, ensure_ascii=False)
                    if dj not in m_bef_j:
                        m_bef.append(copy.deepcopy(d))
                mevs[0]["directions_before"] = m_bef
            # Leaving spanners on last event
            s_aft = [d for d in (sevs[-1].get("directions_after") or []) if _is_crossbar_spanner_dir(d)]
            if s_aft:
                m_aft = list(mevs[-1].get("directions_after") or [])
                m_aft_j = {json.dumps(d, sort_keys=True, ensure_ascii=False) for d in m_aft if isinstance(d, dict)}
                for d in s_aft:
                    dj = json.dumps(d, sort_keys=True, ensure_ascii=False)
                    if dj not in m_aft_j:
                        m_aft.append(copy.deepcopy(d))
                mevs[-1]["directions_after"] = m_aft

            # If Pass 2 dropped lyrics completely on a voice while Pass 1 captured aligned lyrics on the exact same
            # primary-note count, graft Pass 1's lyrics onto the matching notes so max mode never loses sung text!
            s_prim = [e for e in sevs if str(e.get("kind") or "note").lower() == "note" and not e.get("chord")]
            m_prim = [e for e in mevs if str(e.get("kind") or "note").lower() == "note" and not e.get("chord")]
            s_has_lyr = any(bool(e.get("lyrics")) for e in s_prim)
            m_has_lyr = any(bool(e.get("lyrics")) for e in m_prim)
            if s_has_lyr and (not m_has_lyr) and len(s_prim) == len(m_prim):
                for se, me in zip(s_prim, m_prim):
                    if se.get("lyrics"):
                        me["lyrics"] = copy.deepcopy(se["lyrics"])

    # 3. Record cross-pass disagreement for deep 4c Ghost arbitration when Pass 1 and Pass 2 differ
    sig_strip = _measure_note_signature(strip_m)
    sig_single = _measure_note_signature(single_m)
    lyr_strip = _measure_lyrics_signature(strip_m)
    lyr_single = _measure_lyrics_signature(single_m)
    if sig_strip != sig_single or lyr_strip != lyr_single:
        dis_rec: dict[str, Any] = {
            "chosen": "single_bar" if use_single else "whole_strip",
            "strip_beat_err": round(strip_err, 4),
            "single_beat_err": round(single_err, 4),
            "strip_note_count": len(sig_strip),
            "single_note_count": len(sig_single),
            "strip_notes_preview": [
                f"s{s}:{p}/{t}{'.'*d}{'+' if c else ''}{'g' if g else ''}{('['+nh+']') if nh else ''}"
                for (s, p, t, d, c, g, nh) in sig_strip[:24]
            ],
            "single_notes_preview": [
                f"s{s}:{p}/{t}{'.'*d}{'+' if c else ''}{'g' if g else ''}{('['+nh+']') if nh else ''}"
                for (s, p, t, d, c, g, nh) in sig_single[:24]
            ],
        }
        if lyr_strip != lyr_single:
            dis_rec["strip_lyrics_preview"] = [f"v{v}#{i}:{tx}" for (v, i, tx) in lyr_strip[:16]]
            dis_rec["single_lyrics_preview"] = [f"v{v}#{i}:{tx}" for (v, i, tx) in lyr_single[:16]]
        merged["_max_pass_disagreement"] = dis_rec
    return merged


def run_step4b_max_two_pass(
    run_dir: Path | str,
    jobs: list[Step4UnitJob],
    step4a_doc: dict[str, Any],
    *,
    dual_image: bool = True,
    model_override: str | None = None,
    enable_thinking: bool = True,
    trust_mode: str = "vlm_first",
    max_workers: int = 4,
    force: bool = False,
    progress_cb: Any = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """MAX precision two-pass reader:
    Pass 1: Whole-strip strong-model scan (cross-bar context + measure boundary verification).
    Pass 2: Verified single-bar 3x-4x zoomed fine scan on strong model.
    Fusion: Intra-bar micro-details from Pass 2 + cross-bar continuity from Pass 1 + disagreement flags for 4c Ghost."""
    t0 = time.perf_counter()
    rd = Path(run_dir)
    step4_dir = rd / "step4_omr"
    single_zoom_dir = step4_dir / "zoom_clean_single"
    single_anch_dir = step4_dir / "anchored_single"
    single_cache_path = step4_dir / "step4b_max_single_bar.json"
    fused_out_path = step4_dir / "step4b_max_fused.json"

    total_two_pass = max(1, len(jobs) * 2)

    def _p1_cb(done_n: int, _tot: int, lbl: str) -> None:
        if progress_cb is not None:
            try:
                progress_cb(done_n, total_two_pass, lbl)
            except Exception:
                pass

    # Pass 1: Whole-strip scan (all units on strong model, medium thinking)
    pass1_doc, stats_p1 = run_step4b(
        rd,
        jobs,
        step4a_doc,
        dual_image=dual_image,
        model_override=model_override,
        enable_thinking=enable_thinking,
        trust_mode=trust_mode,
        density_routing=False,
        dense_1staff_effort="medium",
        dense_multistaff_effort="medium",
        max_workers=max_workers,
        force=force,
        progress_cb=_p1_cb,
    )

    layout_run_id = jobs[0].layout_run_id if jobs else ""
    skill_prompt = load_skill_prompt()
    s4a_by_unit = {str(u["unit_key"]): u for u in (step4a_doc.get("units") or []) if u.get("unit_key")}
    p1_by_unit = {str(u["unit_key"]): u for u in (pass1_doc.get("units") or []) if u.get("unit_key")}

    existing_p2 = None if force else load_json_if_exists(single_cache_path)
    cached_single: dict[str, dict[str, Any]] = {}
    if (
        isinstance(existing_p2, dict)
        and existing_p2.get("schema_version") == "step4b_max_single_v1"
        and existing_p2.get("layout_run_id") == layout_run_id
    ):
        for sc in existing_p2.get("single_bar_calls") or []:
            ck = f"{sc.get('unit_key')}::m{sc.get('global_m')}"
            if isinstance(sc.get("measure"), dict):
                cached_single[ck] = sc

    lock = threading.Lock()
    p2_counters = {
        "api_calls": 0,
        "reused": 0,
        "skipped_2x_or_empty": 0,
        "disagreements": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "total_tokens": 0,
        "model_used": model_override or stats_p1.get("model") or "",
    }
    fused_by_ukey: dict[str, dict[str, Any]] = {}

    def _run_unit_pass2(job: Step4UnitJob) -> None:
        u4a = s4a_by_unit.get(job.unit_key) or {}
        u_p1 = p1_by_unit.get(job.unit_key) or {}
        p1_ms = list(u_p1.get("measures") or [])
        m_anchors: dict[int, list[dict[str, Any]]] = {
            int(m["global_m"]): list(m.get("anchors") or [])
            for m in (u4a.get("measures") or [])
        }
        p1_by_gm = {int(m.get("global_m") or 0): m for m in p1_ms}

        # Determine which bars have verified normal boundaries (skip confirmed 2x missed-barline & pure all-rest bars)
        bar_indices_to_scan: list[int] = []
        active_ts = None
        for tsp in job.time_signatures_prior:
            if isinstance(tsp, dict) and int(tsp.get("bar_in_system") or 0) == 1 and tsp.get("value"):
                active_ts = str(tsp["value"])
                break

        ts_by_gm: dict[int, str | None] = {}
        for bi in range(len(job.measure_boxes)):
            gm = job.global_m_start + bi
            sm = p1_by_gm.get(gm) or {}
            if sm.get("time_sig"):
                active_ts = str(sm["time_sig"])
            ts_by_gm[gm] = active_ts

            # Skip pure empty/all-rest bar when BOTH Pass 1 and 4a see 0 notes
            p1_notes = _measure_note_signature(sm)
            a4_notes = [a for a in (m_anchors.get(gm) or []) if a.get("kind") == "note"]
            if not p1_notes and not a4_notes:
                with lock:
                    p2_counters["skipped_2x_or_empty"] += 1
                continue

            # Skip confirmed 2x missed-barline bar so single-bar slice doesn't cut across a missing barline
            ts_p = parse_time_sig(active_ts) if active_ts else None
            if ts_p is not None and sm.get("voices"):
                exp_q = ts_p[2]
                v_qs = [
                    sum((event_quarters(e) for e in (v.get("events") or [])), 0)
                    for v in (sm.get("voices") or [])
                    if not (len(v.get("events") or []) == 1 and str((v.get("events") or [{}])[0].get("kind") or "").lower() == "measure_rest")
                ]
                if v_qs and any(abs(float(vq) - 2.0 * float(exp_q)) <= 1e-3 for vq in v_qs):
                    with lock:
                        p2_counters["skipped_2x_or_empty"] += 1
                    continue

            bar_indices_to_scan.append(bi)

        single_wins = render_single_bar_windows_for_unit(
            job,
            u4a.get("staves_matched") or [],
            m_anchors,
            bar_indices_to_scan,
            single_zoom_dir,
            single_anch_dir,
        )
        win_by_gm = {int(rw["global_m_start"]): rw for rw in single_wins}

        cur_state = _initial_entry_state(
            job,
            {"time_sig": active_ts} if active_ts else None,
            is_new_page=True,
            staves_matched=u4a.get("staves_matched"),
        )

        fused_ms: list[dict[str, Any]] = []
        for bi in range(len(job.measure_boxes)):
            gm = job.global_m_start + bi
            strip_m = p1_by_gm.get(gm)
            if not strip_m:
                continue
            rw = win_by_gm.get(gm)
            if not rw:
                fused_ms.append(strip_m)
                continue

            ck = f"{job.unit_key}::m{gm}"
            with lock:
                cached = cached_single.get(ck)
            if cached is not None:
                single_m = cached["measure"]
                with lock:
                    p2_counters["reused"] += 1
            else:
                win_meta = {
                    "file": rw["window_file"],
                    "resolved_path": rw["zoom_clean_path"],
                    "anchored_path": rw["anchored_path"],
                    "global_m_start": gm,
                    "global_m_end": gm,
                    "has_clef_key_reminder": rw.get("has_clef_key_reminder", False),
                    "clef_key_may_changed": False,
                    "measures_in_window": rw.get("measures_in_window") or [],
                }
                imgs: list[tuple[bytes, str]] = []
                zp = Path(rw["zoom_clean_path"])
                ap = Path(rw["anchored_path"])
                if dual_image:
                    if zp.exists():
                        imgs.append((zp.read_bytes(), "image/png"))
                    if ap.exists():
                        imgs.append((ap.read_bytes(), "image/png"))
                elif ap.exists():
                    imgs.append((ap.read_bytes(), "image/png"))
                elif zp.exists():
                    imgs.append((zp.read_bytes(), "image/png"))

                bar_state = dict(cur_state, time_sig=ts_by_gm.get(gm) or cur_state.get("time_sig"))
                m_density_u2 = {
                    int(m["global_m"]): (m.get("density") or {})
                    for m in (u4a.get("measures") or [])
                    if m.get("global_m") is not None
                }
                prompt = _build_window_prompt(
                    job,
                    win_meta,
                    m_anchors,
                    bar_state,
                    dual_image=(len(imgs) >= 2),
                    staves_matched=u4a.get("staves_matched"),
                    trust_mode=trust_mode,
                    m_density=m_density_u2,
                )
                if enable_thinking:
                    prompt = (
                        "MAX PRECISION SINGLE-BAR ZOOM PASS: Inspect every notehead (including special percussion/harmonic "
                        "notehead shapes x/circle-x/diamond/triangle/slash), ledger line, accidental, chord, grace note, "
                        "tuplet, dot, articulation, dynamic, and aligned sung lyric syllable in this 4x zoomed single measure.\n\n"
                        + prompt
                    )

                single_m = None
                for attempt in range(2):
                    req_p = prompt if attempt == 0 else (prompt + "\n\nOutput strictly valid compact JSON only.")
                    resp = call_vision_with_override(
                        imgs,
                        req_p,
                        system_prompt=skill_prompt,
                        model_override=model_override,
                        enable_thinking_override=enable_thinking,
                        thinking_effort="medium",
                        max_tokens=24000 if attempt == 0 else 32768,
                        temperature=0.1,
                        json_mode=True,
                    )
                    usage = resp.get("usage") or {}
                    pt = int(usage.get("prompt_tokens") or 0)
                    ct = int(usage.get("completion_tokens") or 0)
                    tt = int(usage.get("total_tokens") or (pt + ct))
                    rt = max(0, tt - pt - ct)
                    with lock:
                        p2_counters["api_calls"] += 1
                        p2_counters["model_used"] = resp.get("model") or p2_counters["model_used"]
                        p2_counters["prompt_tokens"] += pt
                        p2_counters["completion_tokens"] += ct
                        p2_counters["reasoning_tokens"] += rt
                        p2_counters["total_tokens"] += tt
                    try:
                        parsed = extract_json_object(resp["text"])
                        ms_p = parsed.get("measures")
                        if isinstance(ms_p, list) and ms_p and isinstance(ms_p[0], dict):
                            single_m = dict(ms_p[0])
                            if isinstance(parsed.get("exit_state"), dict):
                                cur_state = parsed["exit_state"]
                            break
                    except Exception:
                        single_m = None

                if single_m is None:
                    fused_ms.append(strip_m)
                    continue

                sc_rec = {
                    "unit_key": job.unit_key,
                    "global_m": gm,
                    "model": p2_counters["model_used"],
                    "measure": single_m,
                }
                with lock:
                    cached_single[ck] = sc_rec
                    atomic_write_json(
                        single_cache_path,
                        {
                            "schema_version": "step4b_max_single_v1",
                            "layout_run_id": layout_run_id,
                            "model": p2_counters["model_used"],
                            "single_bar_calls": list(cached_single.values()),
                        },
                    )

            merged_m = merge_strip_and_single_bar_measure(strip_m, single_m, ts_by_gm.get(gm))
            if merged_m.get("_max_pass_disagreement"):
                with lock:
                    p2_counters["disagreements"] += 1
            fused_ms.append(merged_m)

        u_fused = dict(u_p1)
        u_fused["measures"] = fused_ms
        u_fused["max_two_pass"] = True
        with lock:
            fused_by_ukey[job.unit_key] = u_fused

    workers = max(1, min(int(max_workers), len(jobs)))
    done_p2 = 0

    def _run_p2_and_emit(job: Step4UnitJob) -> None:
        nonlocal done_p2
        _run_unit_pass2(job)
        with lock:
            done_p2 += 1
            cur_d = len(jobs) + done_p2
        if progress_cb is not None:
            try:
                progress_cb(cur_d, total_two_pass, job.label_zh or job.canonical_instrument or job.unit_key)
            except Exception:
                pass

    if workers <= 1:
        for job in jobs:
            _run_p2_and_emit(job)
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_run_p2_and_emit, job) for job in jobs]
            for fut in as_completed(futs):
                fut.result()

    fused_units = [fused_by_ukey[j.unit_key] for j in jobs if j.unit_key in fused_by_ukey]
    fused_doc = {
        "schema_version": "step4b_max_fused_v1",
        "layout_run_id": layout_run_id,
        "model": p2_counters["model_used"],
        "max_two_pass": True,
        "units": fused_units,
    }
    atomic_write_json(fused_out_path, fused_doc)

    combined_stats = {
        **stats_p1,
        "max_two_pass": True,
        "pass1_whole_strip_calls": stats_p1.get("api_calls", 0),
        "pass2_single_bar_calls": p2_counters["api_calls"],
        "pass2_single_bar_reused": p2_counters["reused"],
        "pass2_skipped_2x_or_empty": p2_counters["skipped_2x_or_empty"],
        "cross_pass_disagreements": p2_counters["disagreements"],
        "api_calls": int(stats_p1.get("api_calls", 0)) + p2_counters["api_calls"],
        "prompt_tokens": int(stats_p1.get("prompt_tokens", 0)) + p2_counters["prompt_tokens"],
        "completion_tokens": int(stats_p1.get("completion_tokens", 0)) + p2_counters["completion_tokens"],
        "reasoning_tokens": int(stats_p1.get("reasoning_tokens", 0)) + p2_counters["reasoning_tokens"],
        "total_tokens": int(stats_p1.get("total_tokens", 0)) + p2_counters["total_tokens"],
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    return fused_doc, combined_stats
