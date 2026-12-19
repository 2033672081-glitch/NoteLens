"""NoteLens Step 6 Integrated Harmony & Musical Form Report Exporter (HTML / Markdown / PDF).

Automatically adapts between two publication-grade analytical templates:
  1. Classical / Romantic Academic Mode:
     - Roman-numeral primary + chord-symbol secondary under-staff annotations
     - 5-lane proportional diagram (TI-SSM recurrence arcs + Macro + Fine + Key/Cadence + Novelty)
     - Exposition vs. Recapitulation / Parallel Section comparison table
  2. Pop / Band Arrangement Mode (auto-selected for modern/pop/jazz style, verse_chorus form, or band parts):
     - Large Pop/Jazz chord symbols primary + practical degree-loop secondary under-staff annotations
     - 5-lane diagram with Hook/Chorus recurrence & key-lift arcs + Arrangement Energy / Active-Parts curve
     - Verse 1 vs. Verse 2 / Chorus 1 vs. Final Chorus arrangement layering comparison table

Automatically crops high-DPI score excerpts directly from NoteLens Step 3 OMR layout
(`step3_page_layout.json` + `pages_raw/`) when available, with graceful no-OMR fallback.
Exports self-contained HTML (with embedded figures and print toolbar), Markdown, and true PDF
via headless Edge/Chrome (`--print-to-pdf`).
"""
from __future__ import annotations

import base64
import html as html_lib
import json
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, FancyBboxPatch
from PIL import Image, ImageDraw, ImageFont

from app.paths import get_roster_out_root
from app.step6_harmony.form_features import FORM_TYPE_ZH, build_form_dossier
from app.step6_harmony.pipeline import get_step6_store_dir

plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "SimHei",
    "PingFang SC", "Hiragino Sans GB", "STHeiti", "Arial Unicode MS",
    "Noto Sans CJK SC", "WenQuanYi Micro Hei",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

_BAND_KEYWORDS = (
    "electric guitar", "acoustic guitar", "rhythm guitar", "lead guitar", "guitar",
    "electric bass", "bass guitar", "slap bass", "synth bass",
    "drum kit", "drum set", "drumset", "drums",
    "synth", "synthesizer", "keyboard", "ukulele", "banjo", "lead vocal",
    "吉他", "电吉他", "木吉他", "贝斯", "电贝斯", "架子鼓", "爵士鼓", "主唱", "合成器",
)


def _load_pil_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "C:/Windows/Fonts/msyhbd.ttc",
            "C:/Windows/Fonts/simhei.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "/System/Library/Fonts/PingFang.ttc",
            "/System/Library/Fonts/STHeiti Medium.ttc",
            "/Library/Fonts/Arial Unicode.ttf",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "C:/Windows/Fonts/msyh.ttc",
            "C:/Windows/Fonts/simsun.ttc",
            "C:/Windows/Fonts/arial.ttf",
            "/System/Library/Fonts/PingFang.ttc",
            "/System/Library/Fonts/STHeiti Light.ttc",
            "/Library/Fonts/Arial Unicode.ttf",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for fp in candidates:
        if Path(fp).is_file():
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _fmt_roman(roman: str) -> str:
    r = str(roman or "").strip()
    if not r:
        return ""
    return (
        r.replace("Cad64", "K64")
        .replace("V(b64)", "i64")
        .replace("#viio", "vii°")
        .replace("viio", "vii°")
        .replace("iio", "ii°")
    )


def _short_key_label(local_key: str) -> str:
    s = str(local_key or "").strip()
    if not s:
        return ""
    parts = s.split()
    root = parts[0]
    mode = parts[1].lower() if len(parts) > 1 else ""
    if mode.startswith("min"):
        return f"{root.lower()}:"
    return f"{root}:"


def _inspect_xml_parts_and_energy(xml_path: Path | None, total_m: int) -> dict[str, Any]:
    """Extract part names, band detection, and bar-by-bar active part count / note density."""
    info: dict[str, Any] = {
        "part_names": [],
        "is_band": False,
        "bar_density": [0.0] * max(1, total_m),
        "bar_active_parts": [0] * max(1, total_m),
    }
    if not xml_path or not xml_path.is_file():
        return info
    try:
        root = ET.parse(xml_path).getroot()
    except Exception:
        return info

    plist = root.find("part-list")
    if plist is not None:
        for sp in plist.findall("score-part"):
            nm = (sp.findtext("part-name") or sp.findtext("score-instrument/instrument-name") or "").strip()
            if nm:
                info["part_names"].append(nm)
    joined = " ".join(info["part_names"]).lower()
    if any(k in joined for k in _BAND_KEYWORDS):
        info["is_band"] = True

    parts = root.findall("part")
    if total_m <= 0 and parts:
        total_m = len(parts[0].findall("measure"))
        info["bar_density"] = [0.0] * max(1, total_m)
        info["bar_active_parts"] = [0] * max(1, total_m)

    for part in parts:
        ms = part.findall("measure")
        for idx, m_el in enumerate(ms):
            if idx >= total_m:
                break
            cnt = 0
            for n in m_el.findall("note"):
                if n.find("rest") is None and n.find("grace") is None:
                    cnt += 1
            if cnt > 0:
                info["bar_active_parts"][idx] += 1
                info["bar_density"][idx] += cnt
    return info


def detect_report_mode(analysis: dict[str, Any], xml_info: dict[str, Any]) -> str:
    """Return 'pop_band' for pop/band/modern arrangements, otherwise 'classical'."""
    style = str(analysis.get("style") or "classical").strip().lower()
    fa = analysis.get("form_analysis") or {}
    ft = str(fa.get("form_type") or "").strip().lower()
    if ft in ("verse_chorus",):
        return "pop_band"
    if xml_info.get("is_band"):
        return "pop_band"
    if style in ("pop", "jazz", "rock", "band"):
        return "pop_band"
    if style == "modern":
        # Check if macro labels use Verse/Chorus/Hook/Bridge
        lbls = " ".join(str(s.get("label") or "") + " " + str(s.get("canonical") or "") for s in (fa.get("macro_sections") or []))
        if any(k in lbls.lower() for k in ("verse", "chorus", "bridge", "主歌", "副歌", "前奏")):
            return "pop_band"
    return "classical"


def locate_omr_run_dir(analysis: dict[str, Any]) -> Path | None:
    """Find the originating Step 2/3 OMR run directory containing step3_page_layout.json."""
    run_id = str(analysis.get("run_id") or "").strip()
    xml_p = Path(str(analysis.get("xml_path") or ""))

    candidates: list[Path] = []
    if xml_p.is_file():
        # Typical layout: <run_dir>/step5_omr/xxx.musicxml or <run_dir>/step4_omr/xxx.musicxml
        for parent in [xml_p.parent, xml_p.parent.parent, xml_p.parent.parent.parent]:
            if (parent / "step3_page_layout.json").is_file():
                candidates.append(parent)
    roster_root = get_roster_out_root()
    if run_id and roster_root.is_dir():
        direct = roster_root / run_id
        if (direct / "step3_page_layout.json").is_file():
            candidates.append(direct)
        for d in roster_root.iterdir():
            if d.is_dir() and (d.name == run_id or d.name.endswith(f"_{run_id}") or run_id in d.name):
                if (d / "step3_page_layout.json").is_file():
                    candidates.append(d)
    for c in candidates:
        if (c / "step3_page_layout.json").is_file() and (c / "pages_raw").is_dir():
            return c
    return None


class Step3ScoreCropper:
    """Pixel-accurate measure-range cropper with aligned under-staff harmony rendering."""

    def __init__(self, omr_run_dir: Path):
        self.run_dir = Path(omr_run_dir)
        self.layout = json.loads((self.run_dir / "step3_page_layout.json").read_text(encoding="utf-8"))
        self.measure_index: dict[int, dict[str, Any]] = {}
        self._page_cache: dict[int, Image.Image] = {}

        for pg in self.layout.get("pages") or []:
            pno = int(pg["page_no"])
            raw_rel = pg.get("raw_file") or f"pages_raw/page_{pno:03d}.png"
            raw_path = self.run_dir / raw_rel
            if not raw_path.is_file():
                raw_path = self.run_dir / "pages_raw" / f"page_{pno:03d}.png"
            if not raw_path.is_file():
                continue
            for sys_obj in pg.get("systems") or []:
                m_start = int(sys_obj["global_m_start"])
                m_end = int(sys_obj["global_m_end"])
                boxes = sys_obj.get("measure_boxes") or []
                y0 = float(sys_obj["y0"])
                y1 = float(sys_obj["y1"])
                sp = float(sys_obj.get("sp") or 13.0)
                first_x0 = float(boxes[0][0]) if boxes else 0.0
                header_x0 = max(0.0, first_x0 - sp * 2.2)
                header_x1 = first_x0 + sp * 9.8
                for idx, m_num in enumerate(range(m_start, m_end + 1)):
                    if idx >= len(boxes):
                        break
                    bx0, bx1 = float(boxes[idx][0]), float(boxes[idx][1])
                    self.measure_index[m_num] = {
                        "page_no": pno,
                        "raw_path": raw_path,
                        "sys_idx": int(sys_obj["system_idx"]),
                        "sys_m_start": m_start,
                        "sys_m_end": m_end,
                        "y0": y0,
                        "y1": y1,
                        "sp": sp,
                        "x0": bx0,
                        "x1": bx1,
                        "header_x0": header_x0,
                        "header_x1": min(header_x1, float(boxes[0][1]) - sp * 1.5) if boxes else header_x1,
                    }

    def _get_page(self, pno: int, raw_path: Path) -> Image.Image:
        if pno not in self._page_cache:
            self._page_cache[pno] = Image.open(raw_path).convert("RGB")
        return self._page_cache[pno]

    def crop_excerpt(
        self,
        m_start: int,
        m_end: int,
        out_path: Path,
        *,
        annotations: list[tuple[int, str, tuple[int, int, int]]] | None = None,
        harmony_by_measure: dict[int, list[dict[str, Any]]] | None = None,
        key_labels_by_measure: dict[int, str] | None = None,
        beats_by_measure: dict[int, float] | None = None,
        pop_mode: bool = False,
        max_width: int = 1500,
    ) -> Path | None:
        ms = [m for m in range(m_start, m_end + 1) if m in self.measure_index]
        if not ms:
            return None

        groups: list[list[int]] = []
        for m in ms:
            info = self.measure_index[m]
            key = (info["page_no"], info["sys_idx"])
            if not groups or (self.measure_index[groups[-1][-1]]["page_no"], self.measure_index[groups[-1][-1]]["sys_idx"]) != key:
                groups.append([m])
            else:
                groups[-1].append(m)

        ann_map: dict[int, list[tuple[str, tuple[int, int, int]]]] = {}
        for am, atxt, acol in (annotations or []):
            ann_map.setdefault(int(am), []).append((atxt, acol))

        h_map = harmony_by_measure or {}
        k_map = key_labels_by_measure or {}
        b_map = beats_by_measure or {}
        has_harmony = bool(h_map)

        f_tag = _load_pil_font(21, bold=True)
        f_pri = _load_pil_font(21, bold=True)
        f_sec = _load_pil_font(16, bold=False)
        f_key = _load_pil_font(18, bold=True)

        strips: list[Image.Image] = []
        for grp in groups[:3]:  # Cap excerpt height at 3 systems so large scores stay readable
            first = self.measure_index[grp[0]]
            last = self.measure_index[grp[-1]]
            img = self._get_page(first["page_no"], first["raw_path"])
            iw, ih = img.size
            sp = first["sp"]

            pad_top = int(round(sp * 5.0))
            pad_bot = int(round(sp * 5.8))
            cy0 = max(0, int(round(first["y0"])) - pad_top)
            cy1 = min(ih, int(round(first["y1"])) + pad_bot)
            # Guard against huge full-orchestra page systems (>1100px tall) by scaling cleanly later
            top_label_h = 42
            bot_harm_h = 66 if has_harmony else 0

            starts_mid_sys = (grp[0] > first["sys_m_start"])
            if starts_mid_sys:
                hx0 = max(0, int(round(first["header_x0"])))
                hx1 = min(iw, int(round(first["header_x1"])))
                bx0 = max(0, int(round(first["x0"])) - 3)
                bx1 = min(iw, int(round(last["x1"])) + int(round(sp * 0.9)))
                if hx1 <= hx0 + 10 or bx1 <= bx0 + 10:
                    continue
                stub = img.crop((hx0, cy0, hx1, cy1))
                d_stub = ImageDraw.Draw(stub)
                d_stub.rectangle(
                    [(0, 0), (min(stub.width, int(round(sp * 4.2))), max(0, pad_top - int(round(sp * 0.8))))],
                    fill=(255, 255, 255),
                )
                body = img.crop((bx0, cy0, bx1, cy1))
                strip = Image.new("RGB", (stub.width + body.width, top_label_h + (cy1 - cy0) + bot_harm_h), (255, 255, 255))
                strip.paste(stub, (0, top_label_h))
                strip.paste(body, (stub.width, top_label_h))
                x_offset = stub.width - bx0
            else:
                lx0 = max(0, int(round(first["header_x0"])) - int(round(sp * 0.6)))
                rx1 = min(iw, int(round(last["x1"])) + int(round(sp * 0.9)))
                if rx1 <= lx0 + 10:
                    continue
                body = img.crop((lx0, cy0, rx1, cy1))
                strip = Image.new("RGB", (body.width, top_label_h + body.height + bot_harm_h), (255, 255, 255))
                strip.paste(body, (0, top_label_h))
                x_offset = -lx0

            draw = ImageDraw.Draw(strip)
            staff_bot_y = top_label_h + (cy1 - cy0)
            if has_harmony:
                draw.rectangle([(0, staff_bot_y), (strip.width, strip.height)], fill=(248, 250, 252))
                draw.line([(0, staff_bot_y), (strip.width, staff_bot_y)], fill=(214, 222, 232), width=2)

            for m in grp:
                mi = self.measure_index[m]
                mx0 = int(round(mi["x0"] + x_offset))
                mx1 = int(round(mi["x1"] + x_offset))
                if m in ann_map:
                    for tag_txt, tag_col in ann_map[m]:
                        tb = draw.textbbox((0, 0), tag_txt, font=f_tag)
                        tw, th = tb[2] - tb[0], tb[3] - tb[1]
                        px = max(4, min(strip.width - tw - 18, mx0))
                        pill_bot = 4 + th + 12
                        for yy in range(pill_bot + 2, staff_bot_y - 4, 10):
                            draw.line([(mx0, yy), (mx0, min(staff_bot_y - 4, yy + 5))], fill=tag_col, width=2)
                        draw.rounded_rectangle([(px, 4), (px + tw + 18, pill_bot)], radius=6, fill=tag_col)
                        draw.text((px + 9, 8 - tb[1]), tag_txt, fill=(255, 255, 255), font=f_tag)

                if has_harmony:
                    draw.line([(mx0, staff_bot_y + 4), (mx0, strip.height - 6)], fill=(224, 230, 238), width=1)
                    is_sys_first = (m == mi["sys_m_start"])
                    usable_x0 = mx0 + (int(round(sp * 10.2)) if is_sys_first else 10)
                    usable_x1 = max(usable_x0 + 36, mx1 - 8)
                    bar_w = usable_x1 - usable_x0

                    key_dx = 0
                    if m in k_map and k_map[m]:
                        klbl = k_map[m]
                        kb = draw.textbbox((0, 0), klbl, font=f_key)
                        kw, kh = kb[2] - kb[0], kb[3] - kb[1]
                        draw.rounded_rectangle(
                            [(usable_x0, staff_bot_y + 7), (usable_x0 + kw + 12, staff_bot_y + 7 + kh + 10)],
                            radius=4, fill=(27, 58, 92),
                        )
                        draw.text((usable_x0 + 6, staff_bot_y + 11 - kb[1]), klbl, fill=(255, 255, 255), font=f_key)
                        key_dx = kw + 18

                    evs = h_map.get(m) or []
                    bpm = float(b_map.get(m, 4.0) or 4.0)
                    last_x_end = -999
                    for ev_i, ev in enumerate(evs):
                        bt = float(ev.get("beat_in_measure", ev.get("beat", 1.0)) or 1.0)
                        frac = max(0.0, min(0.72, (bt - 1.0) / max(1.0, bpm)))
                        ex = int(round(usable_x0 + key_dx + frac * max(20, bar_w - key_dx)))
                        if ev_i > 0 and ex < last_x_end + 10:
                            ex = last_x_end + 10
                        r_txt = _fmt_roman(ev.get("roman", ""))
                        s_txt = str(ev.get("chord_symbol", ev.get("symbol", "")) or "").strip()
                        # Pop/Band mode puts Chord Symbol on top (bold) & Roman degree underneath; Classical puts Roman on top!
                        pri = s_txt if pop_mode else (r_txt or s_txt)
                        sec = r_txt if pop_mode else (s_txt if r_txt else "")
                        if not pri:
                            continue
                        pb = draw.textbbox((0, 0), pri, font=f_pri)
                        sb = draw.textbbox((0, 0), sec, font=f_sec) if sec else (0, 0, 0, 0)
                        w_ev = max(pb[2] - pb[0], sb[2] - sb[0])
                        if ex + w_ev > mx1 - 2 and ev_i > 0:
                            continue
                        draw.text((ex, staff_bot_y + 7), pri, fill=(22, 56, 94), font=f_pri)
                        if sec:
                            draw.text((ex, staff_bot_y + 37), sec, fill=(92, 106, 124), font=f_sec)
                        last_x_end = ex + w_ev

            strips.append(strip)

        if not strips:
            return None

        pad_x, pad_y, gap_y = 24, 18, 18
        canvas_w = max(s.width for s in strips) + 2 * pad_x
        canvas_h = sum(s.height for s in strips) + gap_y * (len(strips) - 1) + 2 * pad_y
        canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
        y_cur = pad_y
        for s in strips:
            canvas.paste(s, (pad_x, y_cur))
            y_cur += s.height + gap_y

        d_c = ImageDraw.Draw(canvas)
        d_c.rectangle([(0, 0), (canvas_w - 1, canvas_h - 1)], outline=(224, 228, 235), width=2)

        if canvas.width > max_width:
            nh = int(round(canvas.height * (max_width / canvas.width)))
            canvas = canvas.resize((max_width, nh), Image.Resampling.LANCZOS)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(out_path, optimize=True)
        return out_path


def _render_overview_diagram(
    analysis: dict[str, Any],
    features_data: dict[str, Any],
    xml_info: dict[str, Any],
    mode: str,
    out_path: Path,
) -> Path:
    """Render 5-lane proportional diagram tailored to Classical or Pop/Band mode."""
    meta = analysis.get("score_meta") or {}
    total_m = max(1, int(meta.get("measures_count") or features_data.get("total_measures") or 1))
    title = str(analysis.get("source_label") or analysis.get("analysis_id") or "乐谱分析")
    fa = analysis.get("form_analysis") or {}
    comm = analysis.get("commentary") or {}
    macros = fa.get("macro_sections") or comm.get("form_sections") or []
    fines = fa.get("fine_sections") or [
        {"start_measure": p["start_measure"], "end_measure": p["end_measure"], "label": p["title"], "canonical": p["title"][:8]}
        for p in (comm.get("passages") or [])
    ]
    key_segs = analysis.get("key_segments") or []
    recs = features_data.get("recurrences") or []
    pop_mode = (mode == "pop_band")

    fig, ax = plt.subplots(figsize=(14.6, 6.6), dpi=210)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    # Lane 1: TI-SSM Recurrence Arcs
    arc_y = 3.92
    key_arcs = []
    min_lag = max(8, total_m // 7)
    for r in recs:
        ln = int(r.get("len", 0))
        s1, e1 = int(r["src_start"]), int(r["src_end"])
        s2, e2 = int(r["dst_start"]), int(r["dst_end"])
        sh = int(r.get("shift_st", 0))
        if ln >= 4 and (s2 - s1) >= min_lag:
            mid_c = 0.5 * (0.5 * (s1 + e1) + 0.5 * (s2 + e2))
            if any(abs(mid_c - 0.5 * (0.5 * (k[0] + k[1]) + 0.5 * (k[2] + k[3]))) < max(6, total_m * 0.08) for k in key_arcs):
                continue
            key_arcs.append((s1, e1, s2, e2, sh, float(r.get("sim", 0.0))))
    key_arcs.sort(key=lambda x: -((x[1] - x[0]) + (2 if x[4] == 0 else 0)))
    key_arcs = sorted(key_arcs[:4], key=lambda x: x[0])

    arc_heights = [1.0, 1.45, 0.85, 1.25]
    for idx_a, (s1, e1, s2, e2, sh, sim) in enumerate(key_arcs):
        x1, x2 = 0.5 * (s1 + e1), 0.5 * (s2 + e2)
        mid, span = 0.5 * (x1 + x2), abs(x2 - x1)
        h = arc_heights[idx_a % len(arc_heights)]
        col = "#235789" if sh == 0 else "#1E847F"
        ls = "-" if sh == 0 else "--"
        ax.add_patch(Arc((mid, arc_y), width=span, height=2 * h, angle=0, theta1=0, theta2=180, color=col, lw=1.7, ls=ls, alpha=0.84))
        ax.plot([x1, x2], [arc_y, arc_y], "o", color=col, markersize=4.2)
        if pop_mode:
            lbl = f"同调复现 m.{s1}–{e1} → m.{s2}–{e2}" if sh == 0 else f"升/移调 {sh:+d}st m.{s1}–{e1} → m.{s2}–{e2}"
        else:
            lbl = f"原调再现 m.{s1}–{e1} → m.{s2}–{e2} (r={sim:.2f})" if sh == 0 else f"移调 {sh:+d}st m.{s1}–{e1} → m.{s2}–{e2} (r={sim:.2f})"
        ax.text(mid, arc_y + h + 0.08, lbl, ha="center", va="bottom", fontsize=8.2, color=col, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", fc="#FFFFFF", ec="none", alpha=0.92))

    # Lane 2: Macro sections
    m_colors = [("#1B3A5C", "#EBF2F8"), ("#8C4A27", "#FDF2EB"), ("#1D5B4C", "#EBF6F2"), ("#5B3E6B", "#F5EFF8"), ("#2C5282", "#EDF2F7")]
    for idx, s in enumerate(macros):
        st = int(s.get("start_measure", s.get("start", 1)))
        en = int(s.get("end_measure", s.get("end", st)))
        edge, fill = m_colors[idx % len(m_colors)]
        w = max(1.0, en - st + 1)
        ax.add_patch(FancyBboxPatch((st - 0.35, 2.90), max(0.5, w - 0.2), 0.84, boxstyle="round,pad=0.03,rounding_size=0.10",
                                    facecolor=fill, edgecolor=edge, linewidth=1.7))
        lbl = str(s.get("label") or s.get("canonical") or "")
        ktxt = str(s.get("key") or "")
        if w / total_m >= 0.08:
            ax.text(st - 0.5 + w / 2, 3.44 if ktxt else 3.32, f"{lbl} (m.{st}–{en})", ha="center", va="center", fontsize=9.5, fontweight="bold", color=edge)
            if ktxt:
                ax.text(st - 0.5 + w / 2, 3.10, ktxt[:26], ha="center", va="center", fontsize=8.0, color="#4A5568")
        else:
            ax.text(st - 0.5 + w / 2, 3.32, lbl[:6], ha="center", va="center", fontsize=7.8, fontweight="bold", color=edge)

    # Lane 3: Fine sections
    f_colors = ["#235789", "#6D7A8C", "#1E847F", "#6C4B7E", "#C26D2D", "#B4532A", "#1D5B4C"]
    for idx, s in enumerate(fines):
        st = int(s.get("start_measure", s.get("start", 1)))
        en = int(s.get("end_measure", s.get("end", st)))
        col = f_colors[idx % len(f_colors)]
        w = max(0.7, en - st + 0.7)
        ax.add_patch(FancyBboxPatch((st - 0.35, 1.84), w, 0.80, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    facecolor=col, edgecolor="#FFFFFF", linewidth=1.1, alpha=0.92))
        short = str(s.get("canonical") or s.get("label") or "")[:10]
        if w / total_m >= 0.05:
            ax.text(st - 0.35 + w / 2, 2.34, short, ha="center", va="center", fontsize=8.4, fontweight="bold", color="#FFFFFF")
            ax.text(st - 0.35 + w / 2, 2.04, f"{st}–{en}", ha="center", va="center", fontsize=7.2, color="#E8EEF5")
        if s.get("elision_start"):
            ax.plot(st, 1.82, marker="^", color="#D97706", markersize=5.5)

    # Lane 4: Key Ribbon (Classical) OR Key Ribbon + Arrangement Energy Curve (Pop/Band)
    k_palette = ["#235789", "#1E847F", "#C26D2D", "#6C4B7E", "#1D5B4C", "#9A3B26"]
    k_color_map: dict[str, str] = {}
    for seg in key_segs:
        ks = int(seg.get("start_measure", 1))
        ke = int(seg.get("end_measure", ks))
        kl = str(seg.get("local_key") or "")
        if kl not in k_color_map:
            k_color_map[kl] = k_palette[len(k_color_map) % len(k_palette)]
        w = max(1.0, ke - ks + 1)
        ax.add_patch(FancyBboxPatch((ks - 0.35, 1.12), max(0.5, w - 0.2), 0.46, boxstyle="round,pad=0.02,rounding_size=0.06",
                                    facecolor=k_color_map[kl], edgecolor="#FFFFFF", linewidth=1.0, alpha=0.90))
        if w / total_m >= 0.07:
            ax.text(ks - 0.5 + w / 2, 1.35, kl, ha="center", va="center", fontsize=8.2, fontweight="bold", color="#FFFFFF")

    # Lane 5: Ruler + Novelty (Classical) OR Arrangement Energy Density (Pop/Band)
    ax.plot([1, total_m], [0.58, 0.58], color="#94A3B8", lw=1.2)
    step = max(1, (total_m // 12 // 5) * 5 or (2 if total_m <= 20 else 5))
    for tick in range(1, total_m + 1, step):
        if total_m - tick < max(2, step * 0.45):
            continue
        ax.plot([tick, tick], [0.51, 0.65], color="#64748B", lw=1.0)
        ax.text(tick, 0.38, f"m.{tick}", ha="center", va="top", fontsize=7.9, color="#475569")
    ax.plot([total_m, total_m], [0.51, 0.65], color="#64748B", lw=1.0)
    ax.text(total_m, 0.38, f"m.{total_m}", ha="center", va="top", fontsize=7.9, color="#475569")

    if pop_mode and xml_info.get("bar_density"):
        dens = xml_info["bar_density"][:total_m]
        mx_d = max(dens) or 1.0
        xs = list(range(1, len(dens) + 1))
        ys = [0.58 + 0.40 * (d / mx_d) for d in dens]
        ax.fill_between(xs, 0.58, ys, color="#0F766E", alpha=0.22)
        ax.plot(xs, ys, color="#0F766E", lw=1.5)
    else:
        for pk in (features_data.get("novelty_peaks") or [])[:14]:
            pm = int(pk["measure"])
            sc = float(pk["score"])
            ax.plot([pm, pm], [0.58, 0.58 + 0.34 * sc], color="#DC2626", lw=1.4, alpha=0.68)

    ax.text(-total_m * 0.015, 4.55, "TI-SSM\n再现关联", ha="right", va="center", fontsize=8.4, color="#475569", fontweight="bold")
    ax.text(-total_m * 0.015, 3.32, "宏观结构\nMacro", ha="right", va="center", fontsize=8.8, color="#1E293B", fontweight="bold")
    ax.text(-total_m * 0.015, 2.24, "细粒度段落\nFine", ha="right", va="center", fontsize=8.8, color="#1E293B", fontweight="bold")
    ax.text(-total_m * 0.015, 1.35, "调性布局\nKey Ribbon", ha="right", va="center", fontsize=8.4, color="#1E293B", fontweight="bold")
    ax.text(-total_m * 0.015, 0.62, "编曲能量\n小节标尺" if pop_mode else "新奇度峰\n小节标尺", ha="right", va="center", fontsize=8.0, color="#64748B")

    subtitle = "曲式段落、调性色带与编曲能量总图" if pop_mode else "曲式比例、调性布局与常数移调再现总图"
    ax.set_title(f"{title} · {subtitle}", fontsize=13.0, fontweight="bold", color="#0F172A", pad=12)
    ax.set_xlim(-total_m * 0.09, total_m + max(2, total_m * 0.03))
    ax.set_ylim(-0.05, 5.75)
    ax.axis("off")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=210, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    return out_path


def _find_headless_browser() -> str | None:
    for name in ("msedge", "microsoft-edge", "chrome", "chromium", "chromium-browser", "google-chrome"):
        found = shutil.which(name)
        if found:
            return found
    for fp in (
        # Windows
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        # macOS
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
        # Linux
        "/usr/bin/google-chrome",
        "/usr/bin/chromium",
        "/usr/bin/chromium-browser",
        "/usr/bin/microsoft-edge",
    ):
        if Path(fp).is_file():
            return fp
    return None


def convert_html_to_pdf(html_path: Path, pdf_path: Path, timeout_sec: int = 45) -> bool:
    """Render self-contained HTML to crisp vector PDF via headless Edge/Chrome."""
    browser = _find_headless_browser()
    if not browser:
        return False
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    html_uri = html_path.resolve().as_uri()
    cmd = [
        browser,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={str(pdf_path.resolve())}",
        html_uri,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
        if proc.returncode == 0 and pdf_path.is_file() and pdf_path.stat().st_size > 1000:
            return True
    except Exception:
        pass
    # Fallback older --headless flag if --headless=new fails
    try:
        cmd[1] = "--headless"
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
        return proc.returncode == 0 and pdf_path.is_file() and pdf_path.stat().st_size > 1000
    except Exception:
        return False


def _summarize_section_harmony(
    events_by_m: dict[int, list[dict[str, Any]]],
    sm: int,
    em: int,
    pop_mode: bool,
    max_items: int = 8,
) -> str:
    seq: list[str] = []
    for m in range(sm, em + 1):
        for ev in events_by_m.get(m, []):
            tok = str(ev.get("chord_symbol") or "") if pop_mode else (_fmt_roman(ev.get("roman", "")) or str(ev.get("chord_symbol") or ""))
            if tok and (not seq or seq[-1] != tok):
                seq.append(tok)
            if len(seq) >= max_items:
                break
        if len(seq) >= max_items:
            break
    if not seq:
        return "-"
    suffix = " …" if len(seq) >= max_items else ""
    return " – ".join(seq) + suffix


def _img_to_data_uri(fp: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(fp.read_bytes()).decode("ascii")


def _build_tonal_rhythm_summary(
    analysis: dict[str, Any],
    fines: list[dict[str, Any]],
    events_by_m: dict[int, list[dict[str, Any]]],
    total_m: int,
    key_trail: str,
    pop_mode: bool,
) -> list[str]:
    """Build 3 concise, data-backed summary bullets for Section 5."""
    total_ev = sum(len(v) for v in events_by_m.values())
    avg_rate = total_ev / max(1, total_m)
    dense_bars = sorted(m for m, evs in events_by_m.items() if len(evs) >= 3)
    elision_bars = sorted({
        int(s.get("start_measure", s.get("start", 1)))
        for s in fines
        if s.get("elision_start")
    } | {
        int(s.get("end_measure", s.get("end", 1)))
        for s in fines
        if s.get("elision_end")
    })

    b1 = (
        f"调性走向沿 `{key_trail}` 展开，全曲共 {len(analysis.get('key_segments') or []) or 1} 个调性区间。"
        if pop_mode
        else f"宏观调性按 `{key_trail}` 推进，共划分 {len(analysis.get('key_segments') or []) or 1} 个调性段。"
    )
    if elision_bars:
        el_str = "、".join(f"m.{m}" for m in elision_bars[:10])
        b2 = f"全曲检出 {len(elision_bars)} 处段落叠入（{el_str}），其余细粒度段落以常规终止或织体切换衔接。"
    else:
        b2 = f"全曲共切分 {len(fines)} 个细粒度段落，未检出明显跨拍叠入边界。"

    if dense_bars:
        sample_dense = "、".join(f"m.{m}" for m in dense_bars[:8]) + (" 等" if len(dense_bars) > 8 else "")
        b3 = f"平均每小节更换 {avg_rate:.2f} 个和弦；密集换和弦（≥3 次/小节）集中在 {sample_dense}。"
    else:
        b3 = f"全曲和声节奏平稳，平均每小节更换 {avg_rate:.2f} 个和弦。"
    return [b1, b2, b3]


def _collect_risk_audit_items(
    analysis: dict[str, Any],
    features_data: dict[str, Any],
    xml_p: Path,
    macros: list[dict[str, Any]],
    fines: list[dict[str, Any]],
    total_m: int,
    pop_mode: bool,
) -> list[dict[str, Any]]:
    """Collect ALL uncertain / high-risk form, harmony, and OMR positions in compact 1-line form."""
    items: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, str]] = set()

    def _add(sort_m: int, loc: str, kind: str, current: str, reason: str) -> None:
        r_clean = str(reason or "").strip()
        if not r_clean:
            return
        key = (kind, loc, str(current or "").strip())
        if key in seen_keys:
            return
        seen_keys.add(key)
        items.append({
            "sort_m": int(sort_m),
            "loc": loc,
            "kind": kind,
            "current": str(current or "-").strip() or "-",
            "reason": r_clean,
        })

    # --- A. Form Risks ---
    fa = analysis.get("form_analysis") or {}
    nov_peaks = features_data.get("novelty_peaks") or []
    recs = features_data.get("recurrences") or []
    key_change_bars = {int(s.get("start_measure", 1)) for s in (analysis.get("key_segments") or [])}
    rec_starts = {int(r.get("dst_start", 0)) for r in recs} | {int(r.get("src_start", 0)) for r in recs}
    fine_starts = sorted({int(s.get("start_measure", s.get("start", 1))) for s in fines})
    peak_bars = {int(p.get("measure", 0)): float(p.get("score", 0.0)) for p in nov_peaks}

    def _sec_label_at(m: int) -> str:
        for s in fines:
            sm = int(s.get("start_measure", s.get("start", 1)))
            em = int(s.get("end_measure", s.get("end", sm)))
            if sm <= m <= em:
                return str(s.get("label") or s.get("canonical") or "-")
        return "-"

    # A1. Elided boundaries (±1 bar attribution ambiguity)
    elision_map: dict[int, list[str]] = defaultdict(list)
    for s in fines:
        lbl = str(s.get("label") or s.get("canonical") or "")
        if s.get("elision_start"):
            elision_map[int(s.get("start_measure", s.get("start", 1)))].append(lbl)
        if s.get("elision_end"):
            elision_map[int(s.get("end_measure", s.get("end", 1)))].append(lbl)
    for m_el in sorted(elision_map):
        lbls = " / ".join(dict.fromkeys(x for x in elision_map[m_el] if x))
        _add(m_el, f"m.{m_el}", "曲式", lbls or "叠入交界", "终止叠入边界，前后段归属易差 ±1 小节")

    # A2. Unsplit strong novelty peaks (nov >= 0.45 and >= 4 bars away from any fine boundary)
    if total_m >= 16 and fine_starts:
        for pk in sorted(nov_peaks, key=lambda x: int(x.get("measure", 0))):
            pm = int(pk.get("measure", 0))
            sc = float(pk.get("score", 0.0))
            if pm <= 2 or pm >= total_m - 1 or sc < 0.45:
                continue
            dist = min(abs(pm - b) for b in fine_starts)
            if dist >= 4:
                _add(pm, f"m.{pm}", "曲式", _sec_label_at(pm), f"段内新奇度峰（nov={sc:.2f}），存在细分或转折可能")

    # A3. Weak fine boundaries (no nearby novelty peak, key change, or TI-SSM recurrence)
    if total_m >= 24:
        for s in fines:
            sm = int(s.get("start_measure", s.get("start", 1)))
            if sm <= 1 or sm in elision_map:
                continue
            has_peak = any(abs(sm - pm) <= 2 for pm in peak_bars)
            has_key = any(abs(sm - km) <= 1 for km in key_change_bars if km > 1)
            has_rec = any(abs(sm - rm) <= 2 for rm in rec_starts if rm > 1)
            if not (has_peak or has_key or has_rec):
                lbl = str(s.get("label") or s.get("canonical") or "-")
                _add(sm, f"m.{sm}", "曲式", lbl, "边界声学新奇度偏低，切分点存在 ±1–2 小节漂移风险")

    # A4. Agent-reported uncertain form boundaries (optional)
    for ub in fa.get("uncertain_boundaries") or []:
        if not isinstance(ub, dict):
            continue
        m_u = int(ub.get("measure", ub.get("start_measure", 1)) or 1)
        loc_u = f"m.{m_u}" if not ub.get("end_measure") or int(ub.get("end_measure")) <= m_u else f"m.{m_u}–{int(ub['end_measure'])}"
        _add(m_u, loc_u, "曲式", str(ub.get("label") or _sec_label_at(m_u)), str(ub.get("reason") or "边界存在多种切分解释"))

    # --- B. Harmony & OMR Risks ---
    events = analysis.get("events") or []
    merged_susp: dict[tuple[int, int, str], list[str]] = {}
    susp_roman: dict[tuple[int, int, str], str] = {}

    def _ingest_susp(sp_list: list[dict[str, Any]]) -> None:
        for sp in sp_list:
            ms = int(sp.get("measure_start") or sp.get("measure") or 1)
            me = int(sp.get("measure_end") or ms)
            sym = str(sp.get("chord_symbol") or "")
            rom = _fmt_roman(str(sp.get("roman") or ""))
            k = (ms, me, sym)
            if k not in merged_susp:
                merged_susp[k] = []
                susp_roman[k] = rom
            for r in sp.get("reasons") or []:
                rs = str(r).strip()
                if rs and rs not in merged_susp[k]:
                    merged_susp[k].append(rs)

    _ingest_susp(analysis.get("suspicious_spans") or [])
    if xml_p.is_file() and events:
        try:
            from app.step6_harmony.selective_audit import detect_suspicious_spans
            fresh_susp = detect_suspicious_spans(events, xml_p, max_ratio=0.35)
            _ingest_susp(fresh_susp)
        except Exception:
            pass

    susp_bars_covered: set[int] = set()
    for (ms, me, sym), reasons in sorted(merged_susp.items()):
        for mm in range(ms, me + 1):
            susp_bars_covered.add(mm)
        loc = f"m.{ms}" if me <= ms else f"m.{ms}–{me}"
        rom = susp_roman.get((ms, me, sym), "")
        cur = f"{sym} ({rom})" if (pop_mode and rom) else (f"{rom} ({sym})" if (rom and sym) else (rom or sym or "-"))
        _add(ms, loc, "和声", cur, "；".join(reasons[:3]))

    # B2. Low acoustic fit & OMR/sparse-texture tags via salience bundle
    if xml_p.is_file() and events:
        try:
            from app.step6_harmony.counterpoint_salience import acoustic_fit_score, analyze_score_salience_bundle
            bundle = analyze_score_salience_bundle(xml_p, modern_mode=pop_mode)
            beats_map = bundle.get("beats") or {}

            # Check low acoustic fit on events not already flagged
            for ev in events:
                m = int(ev.get("measure_index") or ev.get("measure_start") or 0)
                if m <= 0 or m in susp_bars_covered:
                    continue
                b = float(ev.get("beat_in_measure") or ev.get("beat") or 1.0)
                bs = beats_map.get(m) or []
                if not bs:
                    continue
                be = min(bs, key=lambda x: abs(float(x.get("beat", 1.0)) - b))
                sym = str(ev.get("chord_symbol") or "")
                fit = acoustic_fit_score(sym, be)
                if sym and fit < 45.0:
                    rom = _fmt_roman(str(ev.get("roman") or ""))
                    cur = f"{sym} ({rom})" if (pop_mode and rom) else (f"{rom} ({sym})" if rom else sym)
                    _add(m, f"m.{m}", "和声", cur, f"声学音高拟合偏低（{max(0, int(round(fit)))}%），易受外音或转位干扰")

            # Check OMR / sparse texture flags
            tag_desc_map = {
                "CROSS_BAR_ACC_DROP": "跨小节变音记号可能漏记",
                "OMR_REPAIRED_B1": "首拍触发 OMR 自动修补",
                "NO_3RD": "缺三音，大小调性质不唯一",
                "UNISON_ONLY": "单音或齐奏，和声功能需结合上下文",
                "UPPER_TRIAD_OVER_CHROM_BASS": "半音经过低音上叠三和弦，转位易歧义",
            }
            for m_b in sorted(beats_map):
                found_msgs: list[str] = []
                for be in beats_map[m_b]:
                    for t in be.get("tags") or []:
                        for kw, desc in tag_desc_map.items():
                            if kw in str(t) and desc not in found_msgs:
                                found_msgs.append(desc)
                if found_msgs:
                    kind_lbl = "OMR" if any("OMR" in x or "变音" in x for x in found_msgs) else "和声"
                    _add(m_b, f"m.{m_b}", kind_lbl, "-", "；".join(found_msgs[:2]))
        except Exception:
            pass

    # B3. Fallback / low-confidence harmony events not already covered
    for ev in events:
        m = int(ev.get("measure_index") or ev.get("measure_start") or 0)
        if m <= 0 or m in susp_bars_covered:
            continue
        conf = ev.get("confidence")
        low_conf = isinstance(conf, (int, float)) and 0.0 < float(conf) < 0.55
        if low_conf:
            sym = str(ev.get("chord_symbol") or "")
            rom = _fmt_roman(str(ev.get("roman") or ""))
            cur = f"{sym} ({rom})" if (pop_mode and rom) else (f"{rom} ({sym})" if (rom and sym) else (rom or sym))
            _add(m, f"m.{m}", "和声", cur, f"模型置信度偏低（{int(round(float(conf) * 100))}%）")

    # B4. Agent-reported uncertain spots in commentary (optional)
    comm = analysis.get("commentary") or {}
    for us in comm.get("uncertain_spots") or []:
        if not isinstance(us, dict):
            continue
        m_u = int(us.get("measure", us.get("start_measure", 1)) or 1)
        loc_u = f"m.{m_u}" if not us.get("end_measure") or int(us.get("end_measure")) <= m_u else f"m.{m_u}–{int(us['end_measure'])}"
        _add(m_u, loc_u, str(us.get("kind") or "和声"), str(us.get("current") or "-"), str(us.get("reason") or "存在多种和声解释"))

    kind_order = {"曲式": 0, "OMR": 1, "和声": 2}
    items.sort(key=lambda x: (x["sort_m"], kind_order.get(x["kind"], 9), x["loc"]))
    return items


def export_step6_analysis_report(
    analysis: dict[str, Any],
    *,
    build_pdf: bool = True,
) -> dict[str, Any]:
    """Generate complete integrated Form + Harmony report (HTML + MD + optional PDF) for a Step 6 analysis."""
    aid = str(analysis["analysis_id"])
    safe_id = Path(aid).name
    store_dir = get_step6_store_dir() / safe_id
    report_dir = store_dir / "report"
    fig_dir = report_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    meta = analysis.get("score_meta") or {}
    measures = meta.get("measures") or []
    total_m = max(1, int(meta.get("measures_count") or len(measures) or 1))
    title = str(analysis.get("source_label") or safe_id)
    xml_p = Path(str(analysis.get("xml_path") or ""))

    # Load or compute deterministic form_features.json (constant-shift TI-SSM + novelty)
    feat_fp = store_dir / "form_analysis" / "form_features.json"
    if feat_fp.is_file():
        features_data = json.loads(feat_fp.read_text(encoding="utf-8"))
    elif xml_p.is_file():
        features_data = build_form_dossier(xml_p, strip_text_labels=False, out_dir=store_dir / "form_analysis")
    else:
        features_data = {"total_measures": total_m, "novelty_peaks": [], "recurrences": []}

    xml_info = _inspect_xml_parts_and_energy(xml_p if xml_p.is_file() else None, total_m)
    mode = detect_report_mode(analysis, xml_info)
    pop_mode = (mode == "pop_band")

    # Group verified harmony events by measure
    events_by_m: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ev in analysis.get("events") or []:
        mi = int(ev.get("measure_index") or 0)
        if mi > 0:
            events_by_m[mi].append(ev)

    key_labels_by_m: dict[int, str] = {}
    for seg in analysis.get("key_segments") or []:
        sm = int(seg.get("start_measure", 1))
        key_labels_by_m[sm] = _short_key_label(seg.get("local_key", ""))

    beats_by_m = {int(m["index"]): float(m.get("dur_qb") or 4.0) for m in measures if "index" in m}

    # 1. Render 5-lane Overview Architecture Diagram
    diag_fp = _render_overview_diagram(analysis, features_data, xml_info, mode, fig_dir / "fig0_overview.png")

    # 2. Auto-crop up to 5 key high-DPI score excerpts if Step 3 OMR layout exists
    omr_dir = locate_omr_run_dir(analysis)
    fa = analysis.get("form_analysis") or {}
    comm = analysis.get("commentary") or {}
    macros = fa.get("macro_sections") or comm.get("form_sections") or []
    fines = fa.get("fine_sections") or [
        {
            "start_measure": p["start_measure"],
            "end_measure": p["end_measure"],
            "label": p["title"],
            "canonical": p["title"],
            "key": p.get("key_summary", ""),
            "evidence": p.get("intro", ""),
        }
        for p in (comm.get("passages") or [])
    ]
    if not fines and macros:
        fines = macros

    excerpts: list[dict[str, Any]] = []
    if omr_dir is not None and fines:
        try:
            cropper = Step3ScoreCropper(omr_dir)
            # Pick up to 5 evenly spaced / structurally significant section launches
            chosen_idxs: list[int] = []
            if len(fines) <= 5:
                chosen_idxs = list(range(len(fines)))
            else:
                step_f = (len(fines) - 1) / 4.0
                chosen_idxs = sorted({min(len(fines) - 1, int(round(i * step_f))) for i in range(5)})

            tag_cols = [(35, 87, 137), (30, 132, 127), (180, 83, 42), (108, 75, 126), (29, 91, 76)]
            for idx_e, fi in enumerate(chosen_idxs, start=1):
                sec = fines[fi]
                sm = int(sec.get("start_measure", sec.get("start", 1)))
                em = int(sec.get("end_measure", sec.get("end", sm)))
                crop_end = min(em, sm + 7)
                # Include 1 preceding pickup/transition bar if sm > 1 and crop stays compact
                crop_start = max(1, sm - 1) if (sm > 1 and (crop_end - sm) <= 6) else sm
                lbl = str(sec.get("label") or sec.get("canonical") or f"段落 {idx_e}")
                k_part = f" ({sec['key']})" if sec.get("key") else ""
                anns = [(sm, f"{lbl}{k_part}", tag_cols[(idx_e - 1) % len(tag_cols)])]
                fp = cropper.crop_excerpt(
                    crop_start,
                    crop_end,
                    fig_dir / f"fig{idx_e}_m{crop_start}_{crop_end}.png",
                    annotations=anns,
                    harmony_by_measure=events_by_m,
                    key_labels_by_measure=key_labels_by_m,
                    beats_by_measure=beats_by_m,
                    pop_mode=pop_mode,
                )
                if fp is not None:
                    excerpts.append({
                        "index": idx_e,
                        "path": fp,
                        "rel": f"figures/{fp.name}",
                        "start": crop_start,
                        "end": crop_end,
                        "section_label": lbl,
                        "caption": f"谱例 {idx_e}：{lbl}（m.{crop_start}–{crop_end}）—— 自动裁自 NoteLens OMR 高清原谱，谱表下方同步对齐第 6 步核定{'流行和弦与级数' if pop_mode else '和声级数与和弦符号'}。",
                    })
        except Exception:
            excerpts = []

    # 3. Build Parallel / Arrangement Comparison Rows from TI-SSM Recurrences
    recs = features_data.get("recurrences") or []
    comp_rows: list[dict[str, str]] = []
    for r in recs[:6]:
        s1, e1, s2, e2 = int(r["src_start"]), int(r["src_end"]), int(r["dst_start"]), int(r["dst_end"])
        sh = int(r.get("shift_st", 0))
        sim = float(r.get("sim", 0.0))
        h1 = _summarize_section_harmony(events_by_m, s1, e1, pop_mode, max_items=5)
        h2 = _summarize_section_harmony(events_by_m, s2, e2, pop_mode, max_items=5)
        d1 = sum(xml_info["bar_density"][max(0, s1 - 1) : min(total_m, e1)]) / max(1, e1 - s1 + 1)
        d2 = sum(xml_info["bar_density"][max(0, s2 - 1) : min(total_m, e2)]) / max(1, e2 - s2 + 1)
        p1 = max(xml_info["bar_active_parts"][max(0, s1 - 1) : min(total_m, e1)] or [1])
        p2 = max(xml_info["bar_active_parts"][max(0, s2 - 1) : min(total_m, e2)] or [1])
        sh_txt = "原调 (0st)" if sh == 0 else f"移调 ({sh:+d}st)"
        diff_note = (
            f"活跃声部 {p1}→{p2} 轨，音符密度 {d1:.1f}→{d2:.1f}/小节"
            if pop_mode
            else f"TI-SSM 相关性 r={sim:.2f}，音符密度 {d1:.1f}→{d2:.1f}/小节"
        )
        comp_rows.append({
            "span_a": f"m.{s1}–{e1}",
            "span_b": f"m.{s2}–{e2}",
            "shift": sh_txt,
            "harm_a": h1,
            "harm_b": h2,
            "note": diff_note,
        })

    # 4. Prepare Section Rows & Passage Commentary
    ft_zh = fa.get("form_type_zh") or FORM_TYPE_ZH.get(str(fa.get("form_type") or ""), "") or ("流行分段结构" if pop_mode else "综合曲式结构")
    home_key = fa.get("home_key") or meta.get("initial_key_name") or (analysis.get("key_segments") or [{}])[0].get("local_key") or "-"
    parts_desc = "、".join(xml_info["part_names"][:6]) if xml_info["part_names"] else f"{meta.get('parts_count', 1)} 轨"
    key_trail = " → ".join(dict.fromkeys(str(s.get("local_key") or "") for s in (analysis.get("key_segments") or []) if s.get("local_key"))) or home_key

    schema_rows: list[dict[str, Any]] = []
    passages = comm.get("passages") or []
    notes_list = comm.get("notes") or []

    def _macro_for(m: int) -> str:
        for ms in macros:
            if int(ms.get("start_measure", 1)) <= m <= int(ms.get("end_measure", 1)):
                return str(ms.get("label") or "")
        return "-"

    for sec in fines:
        sm = int(sec.get("start_measure", sec.get("start", 1)))
        em = int(sec.get("end_measure", sec.get("end", sm)))
        el = bool(sec.get("elision_start") or sec.get("elision_end"))
        net_len = em - sm + (0 if sec.get("elision_end") else 1)
        h_sum = _summarize_section_harmony(events_by_m, sm, em, pop_mode, max_items=7)
        ev_txt = str(sec.get("evidence") or "").strip()
        if not ev_txt:
            # Borrow overlapping Stage-3 passage intro if available
            for p in passages:
                if int(p["start_measure"]) <= sm <= int(p["end_measure"]):
                    ev_txt = str(p.get("intro") or "").strip()
                    break
        schema_rows.append({
            "macro": _macro_for(sm),
            "label": str(sec.get("label") or sec.get("canonical") or ""),
            "range": f"m.{sm}–{em}" + ("（叠入）" if el else ""),
            "elision": el,
            "net_len": net_len,
            "key": str(sec.get("key") or ""),
            "harmony": h_sum,
            "evidence": ev_txt or "-",
        })

    # 4b. Compute Section 5 Summary & Section 6 Risk/Uncertainty Audit Inventory
    summary_bullets = _build_tonal_rhythm_summary(analysis, fines, events_by_m, total_m, key_trail, pop_mode)
    risk_items = _collect_risk_audit_items(analysis, features_data, xml_p, macros, fines, total_m, pop_mode)

    # 5. Write Markdown Report
    doc_title = f"{title} · {'流行编曲与和声曲式分析报告' if pop_mode else '和声与曲式分析报告'}"
    md_lines = [
        f"# {doc_title}",
        "",
        f"> **体裁 / 架构**：{ft_zh}｜**主调**：{home_key}｜**总小节数**：{total_m}｜**编制**：{parts_desc}",
        f"> **调性轨迹**：`{key_trail}`｜**核定和弦数**：{len(analysis.get('events') or [])}",
        "",
        "---",
        "",
        "## 一、全曲结构、调性布局与和声骨架总览",
        "",
        fa.get("rationale") or "以下汇总由 NoteLens 独立曲式精算模块与第 6 步核定和声数据联合生成。",
        "",
        "![全曲结构与调性总图](figures/fig0_overview.png)",
        "",
        f"| 宏观段落 | 细粒度功能 | 小节区间 | 净长 | 调性 | {'主要和弦循环' if pop_mode else '主要和声进行'} | 结构与编曲依据 |",
        "|---|---|---|---:|---|---|---|",
    ]
    for r in schema_rows:
        md_lines.append(f"| {r['macro']} | **{r['label']}** | {r['range']} | {r['net_len']} | {r['key'] or '-'} | `{r['harmony']}` | {r['evidence']} |")

    md_lines += ["", "---", "", "## 二、典型谱例与逐小节和声分析", ""]
    if excerpts:
        for ex in excerpts:
            md_lines += [f"### {ex['index']}. {ex['section_label']}（m.{ex['start']}–{ex['end']}）", "", f"![谱例 {ex['index']}]({ex['rel']})", f"*{ex['caption']}*", ""]
    else:
        md_lines += ["当前乐谱由外部 MusicXML 直接导入，无 OMR 原谱切片。", ""]

    md_lines += ["---", "", "## 三、分段落和声脉络与小节注解", ""]
    if passages or notes_list:
        for p in passages:
            k_tag = f" · {p['key_summary']}" if p.get("key_summary") else ""
            md_lines.append(f"### {p['title']}（m.{p['start_measure']}–{p['end_measure']}{k_tag}）")
            if p.get("intro"):
                md_lines.append(p["intro"])
            md_lines.append("")
        if notes_list:
            md_lines.append("### 和声转折与声部运动记录")
            for n in notes_list:
                rng = f"m.{n['measure']}–{n['end_measure']}" if int(n.get("end_measure", n["measure"])) > int(n["measure"]) else f"m.{n['measure']}"
                clean_txt = re.sub(r"\{([^{}]+)\}", r"`\1`", str(n.get("text") or ""))
                md_lines.append(f"- **{rng}**：{clean_txt}")
            md_lines.append("")
    else:
        for r in schema_rows:
            md_lines.append(f"- **{r['label']}（{r['range']}）**：`{r['harmony']}`")
        md_lines.append("")

    comp_title = "复现段落编曲配器与和声对照表" if pop_mode else "平行段落与再现部和声结构对照表"
    md_lines += ["---", "", f"## 四、{comp_title}", ""]
    if comp_rows:
        md_lines += [
            "| 首次出现 | 再现 / 复现位置 | 移调关系 | 前段和声 | 后段和声 | 织体与密度变化 |",
            "|---|---|---|---|---|---|",
        ]
        for cr in comp_rows:
            md_lines.append(f"| {cr['span_a']} | {cr['span_b']} | {cr['shift']} | `{cr['harm_a']}` | `{cr['harm_b']}` | {cr['note']} |")
        md_lines.append("")
    else:
        md_lines += ["未检出明显移调或原调大段复现。", ""]

    sec5_title = "调性走向、和声节奏与编曲层次总结" if pop_mode else "全曲调性架构、和声节奏与终止等级总结"
    md_lines += ["---", "", f"## 五、{sec5_title}", ""]
    for idx_s5, b_txt in enumerate(summary_bullets, start=1):
        md_lines.append(f"{idx_s5}. {b_txt}")
    md_lines.append("")

    md_lines += [
        "---",
        "",
        "## 六、待复核与高风险曲式/和声位置清单",
        "",
    ]
    if risk_items:
        md_lines += [
            f"共检出 {len(risk_items)} 处可能存在边界歧义、和声竞争、拟合偏低或 OMR 风险的位置（按小节排序，供快速核对）：",
            "",
            "| 位置 | 类别 | 当前判定 | 风险点 |",
            "|---|---|---|---|",
        ]
        for ri in risk_items:
            md_lines.append(f"| `{ri['loc']}` | {ri['kind']} | `{ri['current']}` | {ri['reason']} |")
    else:
        md_lines.append("未检出明显高风险曲式或和声位置。")

    md_path = report_dir / "analysis_report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # 6. Write Self-Contained Print-Ready HTML Report
    def _esc(s: Any) -> str:
        return html_lib.escape(str(s or ""))

    elision_badge_html = ' <span class="badge-elision">叠入</span>'
    schema_html = "".join(
        f"<tr><td>{_esc(r['macro'])}</td><td><strong>{_esc(r['label'])}</strong></td>"
        f"<td class='mono'>{_esc(r['range'].replace('（叠入）',''))}"
        f"{elision_badge_html if r['elision'] else ''}</td>"
        f"<td class='num'>{r['net_len']}</td><td>{_esc(r['key'] or '-')}</td>"
        f"<td class='harm-cell'>{_esc(r['harmony'])}</td><td>{_esc(r['evidence'])}</td></tr>"
        for r in schema_rows
    )
    if excerpts:
        blocks = []
        for ex in excerpts:
            blocks.append(
                f"<h3>{ex['index']}. {_esc(ex['section_label'])}（m.{ex['start']}–{ex['end']}）</h3>"
                f"<figure><img src=\"{_img_to_data_uri(ex['path'])}\" alt=\"谱例 {ex['index']}\" />"
                f"<figcaption>{_esc(ex['caption'])}</figcaption></figure>"
            )
        excerpts_html = f"<h2>二、典型谱例与逐小节和声分析</h2>{''.join(blocks)}"
    else:
        excerpts_html = "<h2>二、典型谱例与逐小节和声分析</h2><p class='muted-note'>当前乐谱由外部 MusicXML 直接导入，无 OMR 原谱切片。</p>"

    if passages or notes_list:
        p_blocks = []
        for p in passages:
            k_tag = f" · {_esc(p['key_summary'])}" if p.get("key_summary") else ""
            p_blocks.append(
                f"<h3>{_esc(p['title'])}（m.{p['start_measure']}–{p['end_measure']}{k_tag}）</h3>"
                f"<p>{_esc(p.get('intro') or '')}</p>"
            )
        if notes_list:
            def _fmt_note_text(raw_t: Any) -> str:
                esc_t = _esc(raw_t)
                return re.sub(r"\{([^{}]+)\}", r"<code class='harm-cell'>\1</code>", esc_t)

            li_html = "".join(
                f"<li><b>m.{n['measure']}"
                f"{'–' + str(n['end_measure']) if int(n.get('end_measure', n['measure'])) > int(n['measure']) else ''}</b>："
                f"{_fmt_note_text(n['text'])}</li>"
                for n in notes_list
            )
            p_blocks.append(f"<h3>和声转折与声部运动记录</h3><ul>{li_html}</ul>")
        passages_html = f"<h2>三、分段落和声脉络与小节注解</h2>{''.join(p_blocks)}"
    else:
        fallback_li = "".join(
            f"<li><b>{_esc(r['label'])}（{_esc(r['range'])}）</b>：<code class='harm-cell'>{_esc(r['harmony'])}</code></li>"
            for r in schema_rows
        )
        passages_html = f"<h2>三、分段落和声脉络与小节注解</h2><ul>{fallback_li}</ul>"

    if comp_rows:
        c_rows = "".join(
            f"<tr><td class='mono'>{_esc(cr['span_a'])}</td><td class='mono'>{_esc(cr['span_b'])}</td>"
            f"<td>{_esc(cr['shift'])}</td><td class='harm-cell'>{_esc(cr['harm_a'])}</td>"
            f"<td class='harm-cell'>{_esc(cr['harm_b'])}</td><td>{_esc(cr['note'])}</td></tr>"
            for cr in comp_rows
        )
        comp_html = (
            f"<h2>四、{comp_title}</h2>"
            f"<table><thead><tr><th>首次出现</th><th>再现/复现</th><th>移调关系</th>"
            f"<th>前段和声</th><th>后段和声</th><th>织体与密度变化</th></tr></thead>"
            f"<tbody>{c_rows}</tbody></table>"
        )
    else:
        comp_html = f"<h2>四、{comp_title}</h2><p class='muted-note'>未检出明显移调或原调大段复现。</p>"

    def _fmt_summary_bullet(raw_b: Any) -> str:
        return re.sub(r"`([^`]+)`", r'<code class="harm-cell">\1</code>', _esc(raw_b))

    s5_li = "".join(
        f"<li>{_fmt_summary_bullet(b)}</li>"
        for b in summary_bullets
    )
    sec5_html = f"<h2>五、{sec5_title}</h2><div class='summary-box'><ol>{s5_li}</ol></div>"

    def _risk_badge(kind: str) -> str:
        cls = "badge-form" if kind == "曲式" else ("badge-omr" if kind == "OMR" else "badge-harm")
        return f"<span class='risk-badge {cls}'>{_esc(kind)}</span>"

    if risk_items:
        r_rows = "".join(
            f"<tr><td class='mono'>{_esc(ri['loc'])}</td><td>{_risk_badge(ri['kind'])}</td>"
            f"<td class='harm-cell'>{_esc(ri['current'])}</td><td>{_esc(ri['reason'])}</td></tr>"
            for ri in risk_items
        )
        risk_html = (
            f"<h2>六、待复核与高风险曲式/和声位置清单</h2>"
            f"<p class='muted-note'>共检出 {len(risk_items)} 处可能存在边界歧义、和声竞争、拟合偏低或 OMR 风险的位置（按小节排序，简列核对）：</p>"
            f"<table class='risk-table'><thead><tr>"
            f"<th style='width:12%;'>位置</th><th style='width:9%;'>类别</th>"
            f"<th style='width:25%;'>当前判定</th><th>风险点</th>"
            f"</tr></thead><tbody>{r_rows}</tbody></table>"
        )
    else:
        risk_html = "<h2>六、待复核与高风险曲式/和声位置清单</h2><p class='muted-note'>未检出明显高风险曲式或和声位置。</p>"

    mode_badge = "POP / BAND ARRANGEMENT ANALYSIS" if pop_mode else "INTEGRATED HARMONIC &amp; FORMAL ANALYSIS"
    html_text = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{_esc(doc_title)}（NoteLens）</title>
<style>
  :root {{
    --ink: #17202A; --muted: #566573; --navy: #1B3A5C; --teal: #1E847F;
    --line: #DDE3EA; --bg-soft: #F7F9FB;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 32px 20px 64px; background: #EEF2F6; color: var(--ink);
    font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans SC", serif;
    line-height: 1.72; font-size: 14px;
  }}
  .top-actions {{
    max-width: 1020px; margin: 0 auto 14px; display: flex; justify-content: flex-end; gap: 10px;
  }}
  .top-btn {{
    appearance: none; border: 1px solid #CBD5E1; background: #FFFFFF; color: var(--navy);
    padding: 7px 14px; border-radius: 6px; font-size: 13px; font-weight: 600; cursor: pointer;
    text-decoration: none; display: inline-flex; align-items: center; gap: 6px;
  }}
  .top-btn.primary {{ background: var(--navy); color: #FFFFFF; border-color: var(--navy); }}
  .paper {{
    max-width: 1020px; margin: 0 auto; background: #FFFFFF; padding: 48px 54px;
    border-radius: 6px; box-shadow: 0 8px 32px rgba(15, 23, 42, 0.07);
  }}
  .journal-head {{
    display: flex; justify-content: space-between; align-items: center;
    border-bottom: 2px solid var(--navy); padding-bottom: 10px; margin-bottom: 24px;
    font-size: 12px; color: var(--muted); letter-spacing: 0.04em;
  }}
  h1 {{ font-size: 24px; line-height: 1.35; color: #0F172A; margin: 0 0 12px; }}
  .meta-strip {{
    display: flex; flex-wrap: wrap; gap: 8px 18px; background: var(--bg-soft);
    border-left: 3.5px solid var(--navy); padding: 12px 16px; margin: 14px 0 26px;
    font-size: 13px; color: #334155;
  }}
  .meta-strip b {{ color: var(--navy); }}
  h2 {{ font-size: 17.5px; color: var(--navy); border-bottom: 1px solid var(--line); padding-bottom: 6px; margin: 32px 0 14px; }}
  h3 {{ font-size: 14.8px; color: #1E293B; margin: 20px 0 8px; }}
  p, li {{ margin: 0 0 9px; }}
  ul, ol {{ padding-left: 20px; margin: 6px 0 14px; }}
  .muted-note {{ color: var(--muted); font-size: 13px; }}
  .summary-box {{ background: #F5F9F8; border: 1px solid #CBE3DE; border-left: 4px solid var(--teal); padding: 12px 16px; border-radius: 4px; margin: 12px 0 20px; }}
  .summary-box ol {{ margin: 0; }}
  table {{ width: 100%; border-collapse: collapse; margin: 14px 0 22px; font-size: 12.6px; }}
  th {{ background: #F1F5F9; color: var(--navy); text-align: left; font-weight: 700; padding: 9px 8px; border-top: 2px solid var(--navy); border-bottom: 1px solid #CBD5E1; }}
  td {{ padding: 8px; border-bottom: 1px solid var(--line); vertical-align: top; }}
  tr:nth-child(even) td {{ background: #FAFBFD; }}
  .risk-table td, .risk-table th {{ padding: 5px 8px; font-size: 12px; line-height: 1.45; }}
  .risk-badge {{ display: inline-block; font-size: 10.5px; font-weight: 700; padding: 1px 6px; border-radius: 3px; white-space: nowrap; }}
  .badge-form {{ background: #DBEAFE; color: #1E40AF; }}
  .badge-harm {{ background: #FEF3C7; color: #92400E; }}
  .badge-omr {{ background: #FEE2E2; color: #991B1B; }}
  .mono {{ font-family: "Consolas", monospace; white-space: nowrap; font-size: 12px; }}
  .harm-cell {{ font-family: "Consolas", "Microsoft YaHei", monospace; font-size: 11.8px; color: #16385E; font-weight: 600; }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .badge-elision {{ display: inline-block; background: #FEF3C7; color: #B45309; font-size: 10px; padding: 0 5px; border-radius: 3px; font-weight: 600; }}
  figure {{ margin: 16px 0 22px; padding: 12px; background: #FCFDFE; border: 1px solid var(--line); border-radius: 5px; }}
  figure img {{ display: block; width: 100%; height: auto; border-radius: 2px; }}
  figcaption {{ margin-top: 8px; font-size: 12.2px; color: var(--muted); line-height: 1.5; }}
  @page {{ size: A4; margin: 14mm 12mm; }}
  @media print {{
    body {{ background: #FFFFFF; padding: 0; }}
    .no-print {{ display: none !important; }}
    .paper {{ box-shadow: none; padding: 0; max-width: none; }}
    figure {{ break-inside: avoid; }}
    tr {{ break-inside: avoid; }}
  }}
</style>
</head>
<body>
<div class="top-actions no-print">
  <a class="top-btn primary" href="/api/step6/harmony/{_esc(safe_id)}/report/pdf">下载 PDF 报告</a>
  <button class="top-btn" type="button" onclick="window.print()">浏览器打印 / 另存 PDF</button>
</div>
<article class="paper">
  <div class="journal-head">
    <span>NOTELENS · {mode_badge}</span>
    <span>{'高清原谱自动切图 · ' if excerpts else ''}第 6 步核定和声 · 独立曲式精算</span>
  </div>
  <h1>{_esc(doc_title)}</h1>
  <div class="meta-strip">
    <span><b>曲式体裁</b>：{_esc(ft_zh)}</span>
    <span><b>主调</b>：{_esc(home_key)}</span>
    <span><b>调性轨迹</b>：{_esc(key_trail)}</span>
    <span><b>总小节数</b>：{total_m}</span>
    <span><b>编制</b>：{_esc(parts_desc)}</span>
  </div>
  <h2>一、全曲结构、调性布局与和声骨架总览</h2>
  <p>{_esc(fa.get('rationale') or '以下结构与和声分析由 NoteLens 独立曲式模块与第 6 步核定和声联合生成。')}</p>
  <figure>
    <img src="{_img_to_data_uri(diag_fp)}" alt="全曲结构总图" />
    <figcaption>图 1：全曲宏观段落、细粒度功能、调性色带、{'编曲密度曲线' if pop_mode else 'Foote 新奇度峰值'}与常数移调 TI-SSM 再现关联总图。</figcaption>
  </figure>
  <table>
    <thead>
      <tr>
        <th style="width:9%;">宏观</th>
        <th style="width:13%;">细粒度功能</th>
        <th style="width:12%;">小节区间</th>
        <th style="width:5%;">净长</th>
        <th style="width:12%;">调性</th>
        <th style="width:22%;">{'主要和弦循环' if pop_mode else '主要和声进行'}</th>
        <th>结构与编曲依据</th>
      </tr>
    </thead>
    <tbody>{schema_html}</tbody>
  </table>
  {excerpts_html}
  {passages_html}
  {comp_html}
  {sec5_html}
  {risk_html}
</article>
</body>
</html>
"""
    html_path = report_dir / "analysis_report.html"
    html_path.write_text(html_text, encoding="utf-8")

    pdf_path = report_dir / "analysis_report.pdf"
    pdf_ok = False
    if build_pdf:
        pdf_ok = convert_html_to_pdf(html_path, pdf_path)

    return {
        "analysis_id": safe_id,
        "mode": mode,
        "html_path": str(html_path),
        "md_path": str(md_path),
        "pdf_path": str(pdf_path) if pdf_ok else "",
        "pdf_ok": pdf_ok,
        "excerpts_count": len(excerpts),
        "omr_cropped": bool(excerpts),
        "risk_items_count": len(risk_items),
    }
