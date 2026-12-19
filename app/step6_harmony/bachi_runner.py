"""BACHI in-memory PyTorch runner (direct concert-pitch piano roll, zero MIDI/music21 dependency),
offline DP local-key segmenter, and pure-Python template fallback when weights are absent.
"""
from __future__ import annotations

import math
import os
import pickle
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np

from app.paths import PROJECT_ROOT, load_local_env
from app.step6_harmony.nct_weighter import (
    WeightedNote,
    build_concert_pianoroll,
    extract_score_meta,
    weighted_pc_profile,
)

PC_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
PC_FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
KEY_NAME_MAJ = ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
KEY_NAME_MIN = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B"]

NOTE_TO_PC: dict[str, int] = {
    "C": 0, "B#": 0, "C#": 1, "Db": 1, "D-": 1, "D": 2,
    "D#": 3, "Eb": 3, "E-": 3, "E": 4, "Fb": 4, "F-": 4,
    "F": 5, "E#": 5, "F#": 6, "Gb": 6, "G-": 6, "G": 7,
    "G#": 8, "Ab": 8, "A-": 8, "A": 9, "A#": 10, "Bb": 10, "B-": 10,
    "B": 11, "Cb": 11, "C-": 11,
}

BACHI_QUAL_MAP = {
    "M": "M", "m": "m", "o": "o", "+": "+",
    "D7": "D7", "m7": "m7", "M7": "M7",
    "/o7": "hdim7", "o7": "dim7", "hdim7": "hdim7", "dim7": "dim7",
}

# Krumhansl-Kessler / Temperley tonal profiles for offline local-key estimation
KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float64)
KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float64)
KS_MAJOR = (KS_MAJOR - KS_MAJOR.mean()) / (KS_MAJOR.std() + 1e-8)
KS_MINOR = (KS_MINOR - KS_MINOR.mean()) / (KS_MINOR.std() + 1e-8)

_MODEL_LOCK = threading.Lock()
_CACHED_BACHI: dict[str, Any] = {}


def parse_note_pc(name: str | None) -> int | None:
    if not name:
        return None
    s = str(name).strip().replace("♯", "#").replace("♭", "b")
    if s in NOTE_TO_PC:
        return NOTE_TO_PC[s]
    if len(s) >= 1 and s[0].upper() + s[1:] in NOTE_TO_PC:
        return NOTE_TO_PC[s[0].upper() + s[1:]]
    return None


def format_key_name(key_pc: int, key_mode: str) -> str:
    pc = key_pc % 12
    if key_mode == "minor":
        return f"{KEY_NAME_MIN[pc]} minor"
    return f"{KEY_NAME_MAJ[pc]} major"


def resolve_bachi_paths() -> tuple[Path | None, Path | None]:
    """Locate (bachi_repo_dir, bachi_weights_dir) cleanly without requiring repo duplication."""
    load_local_env()
    env_w = (os.environ.get("NOTELENS_BACHI_WEIGHTS") or "").strip()
    env_r = (os.environ.get("NOTELENS_BACHI_REPO") or "").strip()

    w_cands = [
        Path(env_w) if env_w else None,
        PROJECT_ROOT / "vendor" / "bachi" / "weights" / "bachi_classical",
        PROJECT_ROOT / "outputs" / "models" / "bachi_classical",
    ]
    r_cands = [
        Path(env_r) if env_r else None,
        PROJECT_ROOT / "vendor" / "bachi",
    ]

    w_dir = next(
        (p for p in w_cands if p is not None and (p / "best_model.pt").is_file() and (p / "config.yaml").is_file()),
        None,
    )
    r_dir = next(
        (p for p in r_cands if p is not None and (p / "models" / "variants.py").is_file()),
        None,
    )
    return r_dir, w_dir


def get_bachi_status() -> dict[str, Any]:
    r_dir, w_dir = resolve_bachi_paths()
    ready = bool(r_dir and w_dir)
    return {
        "bachi_ready": ready,
        "engine_mode": "bachi_neural" if ready else "template_fallback",
        "weights_dir": str(w_dir) if w_dir else "",
        "repo_dir": str(r_dir) if r_dir else "",
    }


def _load_bachi_singleton(repo_dir: Path, weights_dir: Path) -> dict[str, Any]:
    cache_key = f"{repo_dir}::{weights_dir}"
    with _MODEL_LOCK:
        if _CACHED_BACHI.get("key") == cache_key:
            return _CACHED_BACHI

        import torch
        import yaml

        repo_str = str(repo_dir)
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)

        from dataset import load_vocabs  # type: ignore
        from models.variants import build_model  # type: ignore

        with (weights_dir / "config.yaml").open("r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        vocabs = load_vocabs(str(weights_dir / "vocab.pkl"))

        experiment = config["experiment"]
        use_key = (
            bool(config.get("use_key", False))
            or bool(config.get("training", {}).get("use_key", False))
            or bool(config.get("model", {}).get("use_key", False))
        )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = build_model(experiment, config["model"], vocabs, use_key=use_key).to(device)
        state = torch.load(weights_dir / "best_model.pt", map_location=device, weights_only=True)
        model.load_state_dict(state)
        model.eval()

        _CACHED_BACHI.clear()
        _CACHED_BACHI.update({
            "key": cache_key,
            "model": model,
            "config": config,
            "vocabs": vocabs,
            "device": device,
            "use_key": use_key,
        })
        return _CACHED_BACHI


def _to_pop_symbol(root_pc: int | None, qual: str, bass_pc: int | None) -> str:
    if root_pc is None:
        return "N"
    r = PC_FLAT[root_pc % 12]
    q_s = {
        "M": "", "m": "m", "o": "dim", "+": "aug",
        "D7": "7", "m7": "m7", "M7": "maj7", "hdim7": "m7b5", "dim7": "dim7",
    }.get(qual, qual)
    sym = f"{r}{q_s}"
    if bass_pc is not None and (bass_pc % 12) != (root_pc % 12):
        sym += f"/{PC_FLAT[bass_pc % 12]}"
    return sym


def _inv_from_root_bass(root_pc: int | None, bass_pc: int | None) -> int | None:
    if root_pc is None or bass_pc is None:
        return None
    diff = (bass_pc - root_pc) % 12
    if diff == 0:
        return 0
    if diff in (3, 4):
        return 1
    if diff in (6, 7, 8):
        return 2
    if diff in (9, 10, 11):
        return 3
    return 0


def run_bachi_on_musicxml(
    xml_path: Path,
    total_qb: float,
    *,
    force_fallback: bool = False,
) -> tuple[list[dict[str, Any]], str]:
    """Run BACHI neural chord recognition directly on concert-pitch MusicXML piano roll.

    Falls back cleanly to soft-NCT template recognition when BACHI weights are unavailable.
    Returns (raw_chord_events, engine_used).
    """
    r_dir, w_dir = resolve_bachi_paths()
    if force_fallback or not (r_dir and w_dir):
        return fallback_template_chords(xml_path, total_qb), "template_fallback"

    import torch

    bundle = _load_bachi_singleton(r_dir, w_dir)
    config = bundle["config"]
    vocabs = bundle["vocabs"]
    model = bundle["model"]
    device = bundle["device"]
    use_key = bundle["use_key"]

    beat_res = int(config["model"]["beat_resolution"])
    label_res = int(config["model"]["label_resolution"])
    seg_len = int(config["model"]["n_beats"]) * beat_res
    pr_to_lbl = max(1, beat_res // label_res)

    pr_np, last_end = build_concert_pianoroll(xml_path, resolution=beat_res)
    if pr_np is None:
        return [], "bachi_neural"

    # BACHI expects (T, 88) float tensor
    pr_t = torch.from_numpy(pr_np.T.copy()).float()
    n_frames = pr_t.shape[0]

    segments, masks = [], []
    for i in range(0, n_frames, seg_len):
        seg = pr_t[i : i + seg_len, :]
        orig_len = seg.shape[0]
        if orig_len < seg_len:
            seg = torch.cat([seg, torch.zeros(seg_len - orig_len, seg.shape[1])], dim=0)
        mask = torch.ones(seg_len, dtype=torch.bool)
        if orig_len < seg_len:
            mask[orig_len:] = False
        segments.append(seg)
        masks.append(mask)

    comps = ["root", "quality", "bass"] + (["key"] if use_key else [])
    preds: dict[str, list[Any]] = {k: [] for k in comps}

    with torch.no_grad():
        for i in range(0, len(segments), 16):
            b_segs = torch.stack(segments[i : i + 16]).to(device)
            b_masks = torch.stack(masks[i : i + 16]).to(device)
            out = model.forward_infer(b_segs, src_key_padding_mask=~b_masks)
            for k in comps:
                if k in out:
                    preds[k].append(out[k].detach().cpu())

    n_target = int(math.ceil(n_frames / pr_to_lbl))
    pred_ids: dict[str, list[int]] = {}
    for k, lst in preds.items():
        if lst:
            cat = torch.cat([p.reshape(-1) for p in lst], dim=0)
            pred_ids[k] = cat[:n_target].long().tolist()

    r_seq = pred_ids.get("root", [])
    q_seq = pred_ids.get("quality", [])
    b_seq = pred_ids.get("bass", [])
    if not r_seq:
        return fallback_template_chords(xml_path, total_qb), "template_fallback"

    inv_root = {v: k for k, v in vocabs["root"].items()}
    inv_qual = {v: k for k, v in vocabs["quality"].items()}
    inv_bass = {v: k for k, v in vocabs["bass"].items()}

    step_qb = 1.0 / max(1, label_res)
    end_limit = max(total_qb, last_end, len(r_seq) * step_qb)
    events: list[dict[str, Any]] = []
    cur_r, cur_q, cur_b = r_seq[0], q_seq[0], b_seq[0]
    cur_start = 0

    def emit(s_idx: int, e_idx: int, ri: int, qi: int, bi: int) -> None:
        t0 = round(s_idx * step_qb, 4)
        t1 = round(min(end_limit, e_idx * step_qb), 4)
        if t1 <= t0 + 1e-4:
            return
        r_str = str(inv_root.get(ri, ""))
        q_str = str(inv_qual.get(qi, ""))
        b_str = str(inv_bass.get(bi, ""))
        r_pc = parse_note_pc(r_str)
        b_pc = parse_note_pc(b_str) if b_str else r_pc
        q_norm = BACHI_QUAL_MAP.get(q_str, "other")
        if r_pc is None:
            q_norm = "other"
            b_pc = None
        events.append({
            "onset_qb": t0,
            "offset_qb": t1,
            "root_pc": r_pc,
            "bass_pc": b_pc,
            "inversion": _inv_from_root_bass(r_pc, b_pc),
            "quality": q_norm,
            "chord_symbol": _to_pop_symbol(r_pc, q_norm, b_pc),
            "raw_label": f"{r_str}_{q_str}_{b_str}",
        })

    for idx in range(1, len(r_seq)):
        if r_seq[idx] != cur_r or q_seq[idx] != cur_q or b_seq[idx] != cur_b:
            emit(cur_start, idx, cur_r, cur_q, cur_b)
            cur_r, cur_q, cur_b = r_seq[idx], q_seq[idx], b_seq[idx]
            cur_start = idx
    emit(cur_start, len(r_seq), cur_r, cur_q, cur_b)
    if events and events[-1]["offset_qb"] < total_qb - 1e-3:
        events[-1]["offset_qb"] = round(total_qb, 4)
    return events, "bachi_neural"


def fallback_template_chords(xml_path: Path, total_qb: float) -> list[dict[str, Any]]:
    """Fast zero-weight pure-Python chord recognizer on soft-NCT weighted measure/beat spans."""
    from app.step6_harmony.nct_weighter import extract_weighted_notes

    w_notes, barlines = extract_weighted_notes(xml_path)
    bars = sorted(barlines)
    if not bars:
        return []
    shapes = [
        ("M", (0, 4, 7)), ("m", (0, 3, 7)), ("o", (0, 3, 6)),
        ("D7", (0, 4, 7, 10)), ("m7", (0, 3, 7, 10)), ("M7", (0, 4, 7, 11)),
        ("hdim7", (0, 3, 6, 10)), ("dim7", (0, 3, 6, 9)),
    ]
    events: list[dict[str, Any]] = []
    for i, b0 in enumerate(bars):
        b1 = bars[i + 1] if i + 1 < len(bars) else max(total_qb, b0 + 4.0)
        # Split long >=3.0b bars into 2 half-bar windows for finer harmonic rhythm
        windows = [(b0, b1)] if (b1 - b0) < 3.0 else [(b0, b0 + (b1 - b0) / 2.0), (b0 + (b1 - b0) / 2.0, b1)]
        for t0, t1 in windows:
            prof = weighted_pc_profile(w_notes, t0, t1)
            tot = sum(prof.values())
            if tot < 0.2:
                continue
            best = None
            for q, ivs in shapes:
                for r in range(12):
                    tpcs = {(r + iv) % 12 for iv in ivs}
                    in_m = sum(prof.get(p, 0.0) for p in tpcs)
                    out_m = tot - in_m
                    cov = sum(1 for p in tpcs if prof.get(p, 0.0) > 0.1 * tot) / len(tpcs)
                    sc = (in_m - 0.65 * out_m) / tot + 0.15 * cov - (0.06 if len(ivs) == 4 else 0.0)
                    if best is None or sc > best[0]:
                        best = (sc, r, q, ivs)
            if best is None:
                continue
            _, r, q, ivs = best
            act = [n for n in w_notes if n.onset_qb < t1 - 1e-4 and n.offset_qb > t0 + 1e-4]
            low_pc = min(act, key=lambda x: x.midi).pc if act else r
            b_pc = low_pc if (low_pc - r) % 12 in ivs else r
            ev = {
                "onset_qb": round(t0, 4),
                "offset_qb": round(t1, 4),
                "root_pc": r,
                "bass_pc": b_pc,
                "inversion": _inv_from_root_bass(r, b_pc),
                "quality": q,
                "chord_symbol": _to_pop_symbol(r, q, b_pc),
                "raw_label": "fallback",
            }
            if events and events[-1]["root_pc"] == r and events[-1]["quality"] == q and events[-1]["bass_pc"] == b_pc:
                events[-1]["offset_qb"] = ev["offset_qb"]
            else:
                events.append(ev)
    if events:
        events[0]["onset_qb"] = 0.0
        events[-1]["offset_qb"] = round(max(total_qb, events[-1]["offset_qb"]), 4)
    return events


def estimate_local_keys_offline(
    w_notes: list[WeightedNote],
    measures: list[dict[str, Any]],
    init_key_pc: int = 0,
    init_mode: str = "major",
    key_granularity: str = "macro",
) -> list[dict[str, Any]]:
    """Offline Krumhansl-Schmuckler + Viterbi DP local-key segmenter over measures.

    Produces clean, stable local-key ribbons without requiring any external API.
    """
    if not measures:
        return [{
            "start_qb": 0.0, "end_qb": 4.0, "start_measure": 1, "end_measure": 1,
            "local_key": format_key_name(init_key_pc, init_mode),
            "key_pc": init_key_pc, "key_mode": init_mode,
        }]

    n_m = len(measures)
    # 24 keys: 0..11 major, 12..23 minor
    templates = np.zeros((24, 12), dtype=np.float64)
    for k in range(12):
        templates[k] = np.roll(KS_MAJOR, k)
        templates[12 + k] = np.roll(KS_MINOR, k)

    # Measure chroma vectors (soft-NCT weighted)
    m_vecs = np.zeros((n_m, 12), dtype=np.float64)
    for i, m in enumerate(measures):
        prof = weighted_pc_profile(w_notes, m["onset_qb"], m["offset_qb"], step=0.5)
        for pc, val in prof.items():
            m_vecs[i, pc % 12] = val

    # 3-measure smoothed window emission for stability
    em = np.zeros((n_m, 24), dtype=np.float64)
    sig_maj_k = init_key_pc % 12
    sig_min_k = 12 + ((init_key_pc - 3) % 12)
    for i in range(n_m):
        lo, hi = max(0, i - 1), min(n_m, i + 2)
        v = m_vecs[lo:hi].sum(axis=0)
        if v.sum() > 1e-4:
            vn = (v - v.mean()) / (v.std() + 1e-8)
            em[i] = templates @ vn / 12.0
        # Gentle prior toward the score's written key signature & its relative minor
        em[i, sig_maj_k] += 0.08
        em[i, sig_min_k] += 0.08

    # Transition penalty (macro keeps long stable sections; fine tracks tighter tonicizations)
    mod_pen = 4.2 if key_granularity == "macro" else 2.2
    dp = np.zeros((n_m, 24), dtype=np.float64)
    back = np.zeros((n_m, 24), dtype=np.int32)
    dp[0] = em[0]
    for i in range(1, n_m):
        for k in range(24):
            scores = dp[i - 1] - mod_pen
            scores[k] = dp[i - 1, k]
            best_p = int(np.argmax(scores))
            dp[i, k] = scores[best_p] + em[i, k]
            back[i, k] = best_p

    path = [0] * n_m
    path[n_m - 1] = int(np.argmax(dp[n_m - 1]))
    for i in range(n_m - 2, -1, -1):
        path[i] = int(back[i + 1, path[i + 1]])

    segs: list[dict[str, Any]] = []
    for i, kid in enumerate(path):
        k_pc = kid % 12
        k_mode = "minor" if kid >= 12 else "major"
        m = measures[i]
        if segs and segs[-1]["key_pc"] == k_pc and segs[-1]["key_mode"] == k_mode:
            segs[-1]["end_qb"] = m["offset_qb"]
            segs[-1]["end_measure"] = m["index"]
        else:
            segs.append({
                "start_qb": m["onset_qb"],
                "end_qb": m["offset_qb"],
                "start_measure": m["index"],
                "end_measure": m["index"],
                "local_key": format_key_name(k_pc, k_mode),
                "key_pc": k_pc,
                "key_mode": k_mode,
            })
    return segs
