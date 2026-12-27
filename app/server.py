"""Minimal Testbench FastAPI server for Copista-28m / 2m OMR experiments."""

from __future__ import annotations

import asyncio
import json
import shutil
import threading
import time
import uuid
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.copista_adapter import (
    CopistaOptions,
    _mp_rescan_single_strip,
    _parse_page_system_breakdown,
    crop_measure_from_page,
    extract_merged_time_sigs,
    generate_page_part_strips,
    parse_page_range,
    patch_merged_measures_from_strip,
    rescan_single_staff_strip,
    run_copista_job,
    suggest_split_lines_for_page,
)
from app.i18n import (
    SUPPORTED_LANGUAGES,
    get_lang_meta,
    get_ui_lang,
    load_locale_bundle,
    normalize_lang,
    set_ui_lang,
    tr as i18n_tr,
)
from app.image_preprocess import preprocess_score_image
from app.llm_client import LLMError, chat as llm_chat, make_vision_probe_png, vision as llm_vision
from app.llm_config import (
    LLM_PRESETS,
    load_config as load_llm_config,
    save_config as save_llm_config,
)
from app.musicxml_merger import auto_align_page_to_template, inspect_page_parts_summary, merge_musicxml_pages, pick_template_page_entry
from app.part_mapper import INSTRUMENT_CATEGORIES, INSTRUMENT_GROUPS, INSTRUMENT_PRESETS, apply_part_mapping, get_preset_clefs, inspect_musicxml_parts
from app.pdf_utils import render_pdf_to_images
from app.percussion_decoder import suggest_percussion_boxes_for_page
from app.score_analyzer import analyze_musicxml_errors, fix_unexpected_clefs
from app.tuplet_fixer import (
    apply_multi_tuplet_groups,
    apply_tuplet_template,
    batch_apply_tuplet_candidates,
    find_tuplet_candidates_in_scope,
    inspect_measure_for_tuplet,
)
from app.weights_manager import get_weights_status, start_weights_download

PROJECT_ROOT = Path(__file__).resolve().parent.parent
JOBS_DIR = PROJECT_ROOT / "outputs" / "jobs"
STATIC_DIR = Path(__file__).resolve().parent / "static"

JOBS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Copista OMR Testbench", version="0.2.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_JOB_LOCK = threading.Lock()
_JOBS: dict[str, dict] = {}


def _load_saved_jobs_on_startup() -> None:
    """Restore persisted jobs from outputs/jobs/*/job_meta.json on server start."""
    if not JOBS_DIR.exists():
        return
    metas: list[tuple[float, Path]] = []
    for d in JOBS_DIR.iterdir():
        if not d.is_dir():
            continue
        mp = d / "job_meta.json"
        if mp.is_file():
            metas.append((mp.stat().st_mtime, mp))
    metas.sort(key=lambda x: x[0], reverse=True)

    for mtime, mp in metas:
        try:
            meta = json.loads(mp.read_text(encoding="utf-8"))
            jid = str(meta.get("job_id") or mp.parent.name)
            fixed_pngs: list[str] = []
            for p_str in (meta.get("png_paths") or []):
                p = Path(p_str)
                if not p.exists():
                    cand = JOBS_DIR / jid / p.parent.name / p.name
                    if cand.exists():
                        p = cand
                if p.exists():
                    fixed_pngs.append(str(p))
            meta["png_paths"] = fixed_pngs
            if meta.get("status") in ("queued", "running"):
                meta["status"] = "prepared" if (fixed_pngs and not meta.get("result")) else "error"
                meta["message"] = "服务曾重启，可重新运行或加载"
            meta["_mtime"] = mtime
            _JOBS[jid] = meta
        except Exception:
            continue


_load_saved_jobs_on_startup()


def _parse_bool(val: str | bool) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in {"1", "true", "yes", "on"}


def _parse_terms(raw: str) -> list[str]:
    return [line.strip() for line in raw.replace(",", "\n").splitlines() if line.strip()]


def _prepare_pages(raw_files: list[Path], job_dir: Path, enable_preprocess: bool) -> list[Path]:
    raw_dir = job_dir / "pages_raw"
    prep_dir = job_dir / "pages_prep"
    raw_dir.mkdir(parents=True, exist_ok=True)

    page_paths: list[Path] = []
    for f in raw_files:
        if f.suffix.lower() == ".pdf":
            rendered = render_pdf_to_images(f, raw_dir, dpi=300)
            page_paths.extend(rendered)
        else:
            dst = raw_dir / f"page_{len(page_paths) + 1:03d}{f.suffix.lower()}"
            shutil.copy2(f, dst)
            page_paths.append(dst)

    if not enable_preprocess:
        return page_paths

    prep_dir.mkdir(parents=True, exist_ok=True)
    prepped: list[Path] = []
    for p in page_paths:
        dst = prep_dir / f"{p.stem}.png"
        preprocess_score_image(p, dst)
        prepped.append(dst)
    return prepped


def _save_job_meta(job_id: str) -> None:
    job = _JOBS.get(job_id)
    if not job:
        return
    meta_path = JOBS_DIR / job_id / "job_meta.json"
    meta_path.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")


def _run_job_thread(
    job_id: str,
    png_paths: list[Path],
    out_dir: Path,
    opts: CopistaOptions,
    only_pages: set[int] | None = None,
) -> None:
    job = _JOBS[job_id]

    def on_progress(done: int, total: int, msg: str) -> None:
        job["done_pages"] = done
        job["total_pages"] = total
        job["message"] = msg

    with _JOB_LOCK:
        job["status"] = "running"
        try:
            result = run_copista_job(png_paths, out_dir, opts, progress_cb=on_progress, only_pages=only_pages)
            merged_p = out_dir / result["merged_file"]
            raw_backup = out_dir / "merged.raw.musicxml"
            if merged_p.exists():
                shutil.copy2(merged_p, raw_backup)
                if job.get("part_mapping"):
                    try:
                        summary = apply_part_mapping(raw_backup, merged_p, job["part_mapping"])
                        fix_unexpected_clefs(merged_p, None, part_mapping=job["part_mapping"])
                        result["parts"] = summary["parts"]
                        result["measures_per_part"] = summary["measures_per_part"]
                    except Exception:
                        job["part_mapping"] = None
            job["protected_tuplet_measures"] = []
            job["dismissed_tuplet_measures"] = []
            job["status"] = "done"
            job["done_pages"] = result["pages"]
            job["total_pages"] = result["pages"]
            job["message"] = "完成"
            job["result"] = result
        except Exception as exc:
            job["status"] = "error"
            job["message"] = str(exc)
        finally:
            _save_job_meta(job_id)


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        return HTMLResponse("<h1>index.html not found</h1>", status_code=404)
    return HTMLResponse(index_file.read_text(encoding="utf-8"))


@app.get("/api/weights/status")
def weights_status(detector: str = "28m") -> JSONResponse:
    return JSONResponse(get_weights_status(detector))


@app.post("/api/weights/download")
def weights_download(payload: dict = Body(default={})) -> JSONResponse:
    detector = str(payload.get("detector", "28m"))
    hf_endpoint = str(payload.get("hf_endpoint", ""))
    return JSONResponse(start_weights_download(detector=detector, hf_endpoint=hf_endpoint))


def _check_weights_or_409(detector: str) -> JSONResponse | None:
    st = get_weights_status(detector)
    if st["ready"]:
        return None
    missing_str = "、".join(st["missing"])
    return JSONResponse(
        status_code=409,
        content={
            "code": "WEIGHTS_MISSING",
            "missing": st["missing"],
            "detail": f"缺少模型权重文件（{missing_str}），请先在上方下载缺失权重。",
        },
    )


@app.post("/api/jobs")
async def create_job(
    files: list[UploadFile] = File(...),
    detector: str = Form("28m"),
    enable_preprocess: str = Form("false"),
    merge_overlapping_staves: str = Form("true"),
    enable_onset: str = Form("true"),
    onset_p: float = Form(0.6),
    enable_rhythm: str = Form("true"),
    enable_pos_fallback: str = Form("true"),
    pos_min: int = Form(-16),
    pos_max: int = Form(18),
    enable_text_ocr: str = Form("false"),
    strong_term_detection: str = Form("false"),
    custom_terms: str = Form(""),
    keep_page_breaks: str = Form("false"),
    remove_slurs: str = Form("false"),
    page_range: str = Form(""),
    enable_percussion: str = Form("false"),
    percussion_bands: str = Form("{}"),
    split_lines: str = Form("{}"),
    split_lines_notes_only: str = Form("true"),
    force_split_grand_staves: str = Form("false"),
    keep_page_time_markers: str = Form("false"),
    page_workers: int = Form(1),
) -> JSONResponse:
    if not files:
        raise HTTPException(status_code=400, detail="请至少上传一个 PDF 或图片文件")
    det_key = "2m" if detector == "2m" else "28m"
    if err := _check_weights_or_409(det_key):
        return err

    job_id = uuid.uuid4().hex[:8]
    job_dir = JOBS_DIR / job_id
    upload_dir = job_dir / "uploads"
    out_dir = job_dir / "out"
    upload_dir.mkdir(parents=True, exist_ok=True)

    saved: list[Path] = []
    for up in files:
        fname = Path(up.filename or "score.pdf").name
        dst = upload_dir / fname
        dst.write_bytes(await up.read())
        saved.append(dst)

    opts = CopistaOptions(
        detector="2m" if detector == "2m" else "28m",
        enable_preprocess=_parse_bool(enable_preprocess),
        merge_overlapping_staves=_parse_bool(merge_overlapping_staves),
        enable_onset=_parse_bool(enable_onset),
        onset_p=float(onset_p),
        enable_rhythm=_parse_bool(enable_rhythm),
        enable_pos_fallback=_parse_bool(enable_pos_fallback),
        pos_min=int(pos_min),
        pos_max=int(pos_max),
        enable_text_ocr=_parse_bool(enable_text_ocr),
        strong_term_detection=_parse_bool(strong_term_detection),
        classify_text_styles=True,
        custom_terms=_parse_terms(custom_terms),
        keep_page_breaks=_parse_bool(keep_page_breaks),
        remove_slurs=_parse_bool(remove_slurs),
        page_range=page_range.strip(),
        enable_percussion=_parse_bool(enable_percussion),
        percussion_bands={int(k): v for k, v in json.loads(percussion_bands or "{}").items() if v},
        split_lines={int(k): v for k, v in json.loads(split_lines or "{}").items() if v},
        split_lines_notes_only=_parse_bool(split_lines_notes_only),
        force_split_grand_staves=_parse_bool(force_split_grand_staves),
        keep_page_time_markers=_parse_bool(keep_page_time_markers),
        page_workers=max(1, min(8, int(page_workers))),
    )

    try:
        png_paths = _prepare_pages(saved, job_dir, opts.enable_preprocess)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"拆图或预处理失败: {exc}") from exc

    if not png_paths:
        raise HTTPException(status_code=400, detail="未提取到有效乐谱页面")

    _JOBS[job_id] = {
        "job_id": job_id,
        "status": "queued",
        "done_pages": 0,
        "total_pages": len(png_paths),
        "message": "排队等待中...",
        "options": asdict(opts),
        "png_paths": [str(p) for p in png_paths],
        "uploads": [str(p) for p in saved],
        "result": None,
    }
    _save_job_meta(job_id)

    threading.Thread(
        target=_run_job_thread,
        args=(job_id, png_paths, out_dir, opts),
        daemon=True,
    ).start()

    return JSONResponse({"job_id": job_id, "total_pages": len(png_paths)})


@app.post("/api/jobs/prepare")
async def prepare_job_pages(
    files: list[UploadFile] = File(...),
    enable_preprocess: str = Form("false"),
) -> JSONResponse:
    """Upload PDF/images and render pages for line-splitting BEFORE running OMR."""
    if not files:
        raise HTTPException(status_code=400, detail="请至少上传一个 PDF 或图片文件")

    job_id = uuid.uuid4().hex[:8]
    job_dir = JOBS_DIR / job_id
    upload_dir = job_dir / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)

    saved: list[Path] = []
    for up in files:
        fname = Path(up.filename or "score.pdf").name
        dst = upload_dir / fname
        dst.write_bytes(await up.read())
        saved.append(dst)

    prep = _parse_bool(enable_preprocess)
    try:
        png_paths = _prepare_pages(saved, job_dir, prep)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"拆图或预处理失败: {exc}") from exc

    if not png_paths:
        raise HTTPException(status_code=400, detail="未提取到有效乐谱页面")

    _JOBS[job_id] = {
        "job_id": job_id,
        "status": "prepared",
        "done_pages": 0,
        "total_pages": len(png_paths),
        "message": "页面已载入，可先划线后开始识别",
        "options": asdict(CopistaOptions(enable_preprocess=prep)),
        "png_paths": [str(p) for p in png_paths],
        "uploads": [str(p) for p in saved],
        "result": None,
    }
    _save_job_meta(job_id)
    return JSONResponse({
        "job_id": job_id,
        "status": "prepared",
        "total_pages": len(png_paths),
        "pages": [
            {"page_no": i, "url": f"/api/jobs/{job_id}/pages/{i}/image"}
            for i in range(1, len(png_paths) + 1)
        ],
    })


@app.post("/api/jobs/{job_id}/reprocess")
async def reprocess_job(
    job_id: str,
    detector: str = Form("28m"),
    enable_preprocess: str = Form("false"),
    merge_overlapping_staves: str = Form("true"),
    enable_onset: str = Form("true"),
    onset_p: float = Form(0.6),
    enable_rhythm: str = Form("true"),
    enable_pos_fallback: str = Form("true"),
    pos_min: int = Form(-16),
    pos_max: int = Form(18),
    enable_text_ocr: str = Form("false"),
    strong_term_detection: str = Form("false"),
    custom_terms: str = Form(""),
    keep_page_breaks: str = Form("false"),
    remove_slurs: str = Form("false"),
    page_range: str = Form(""),
    enable_percussion: str = Form("false"),
    percussion_bands: str = Form("{}"),
    split_lines: str = Form("{}"),
    split_lines_notes_only: str = Form("true"),
    force_split_grand_staves: str = Form("false"),
    keep_page_time_markers: str = Form("false"),
    page_workers: int = Form(1),
) -> JSONResponse:
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在")
    if job["status"] in ("queued", "running"):
        raise HTTPException(status_code=409, detail="当前任务仍在运行")
    det_key = "2m" if detector == "2m" else "28m"
    if err := _check_weights_or_409(det_key):
        return err

    job_dir = JOBS_DIR / job_id
    out_dir = job_dir / "out"
    opts = CopistaOptions(
        detector="2m" if detector == "2m" else "28m",
        enable_preprocess=_parse_bool(enable_preprocess),
        merge_overlapping_staves=_parse_bool(merge_overlapping_staves),
        enable_onset=_parse_bool(enable_onset),
        onset_p=float(onset_p),
        enable_rhythm=_parse_bool(enable_rhythm),
        enable_pos_fallback=_parse_bool(enable_pos_fallback),
        pos_min=int(pos_min),
        pos_max=int(pos_max),
        enable_text_ocr=_parse_bool(enable_text_ocr),
        strong_term_detection=_parse_bool(strong_term_detection),
        classify_text_styles=True,
        custom_terms=_parse_terms(custom_terms),
        keep_page_breaks=_parse_bool(keep_page_breaks),
        remove_slurs=_parse_bool(remove_slurs),
        page_range=page_range.strip(),
        enable_percussion=_parse_bool(enable_percussion),
        percussion_bands={int(k): v for k, v in json.loads(percussion_bands or "{}").items() if v},
        split_lines={int(k): v for k, v in json.loads(split_lines or "{}").items() if v},
        split_lines_notes_only=_parse_bool(split_lines_notes_only),
        force_split_grand_staves=_parse_bool(force_split_grand_staves),
        keep_page_time_markers=_parse_bool(keep_page_time_markers),
        page_workers=max(1, min(8, int(page_workers))),
    )

    prev_prep = bool(job["options"].get("enable_preprocess", False))
    if opts.enable_preprocess != prev_prep:
        png_paths = _prepare_pages([Path(p) for p in job["uploads"]], job_dir, opts.enable_preprocess)
        job["png_paths"] = [str(p) for p in png_paths]
        opts.split_lines = {}
    else:
        png_paths = [Path(p) for p in job["png_paths"]]
        if split_lines.strip():
            opts.split_lines = {int(k): v for k, v in json.loads(split_lines).items() if v}
        else:
            opts.split_lines = dict(job["options"].get("split_lines") or {})
        if percussion_bands.strip():
            opts.percussion_bands = {int(k): v for k, v in json.loads(percussion_bands).items() if v}
        else:
            opts.percussion_bands = dict(job["options"].get("percussion_bands") or {})

    job["status"] = "queued"
    job["done_pages"] = 0
    job["total_pages"] = len(png_paths)
    job["message"] = "复用缓存重算中..."
    job["options"] = asdict(opts)
    job["result"] = None

    threading.Thread(
        target=_run_job_thread,
        args=(job_id, png_paths, out_dir, opts),
        daemon=True,
    ).start()

    return JSONResponse({"job_id": job_id, "total_pages": len(png_paths)})


@app.get("/api/jobs")
def list_jobs() -> JSONResponse:
    items = sorted(_JOBS.values(), key=lambda j: float(j.get("_mtime", time.time())), reverse=True)
    return JSONResponse([
        {
            "job_id": j["job_id"],
            "status": j["status"],
            "total_pages": j.get("total_pages", 0),
            "uploads": [Path(u).name for u in j.get("uploads", [])],
            "updated_at": datetime.fromtimestamp(float(j.get("_mtime", time.time()))).strftime("%m-%d %H:%M"),
            "options": j.get("options") or {},
            "result": j.get("result"),
        }
        for j in items
    ])


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> JSONResponse:
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在")
    return JSONResponse(
        {
            "job_id": job["job_id"],
            "status": job["status"],
            "done_pages": job["done_pages"],
            "total_pages": job["total_pages"],
            "message": job["message"],
            "options": job["options"],
            "result": job["result"],
        }
    )


USER_ENSEMBLES_FILE = PROJECT_ROOT / "outputs" / "user_ensemble_presets.json"

CLASSICAL_ENSEMBLES: list[dict] = [
    {
        "name": "弦乐三重奏 (3: 小提琴/中提琴/大提琴)",
        "presets": ["gm_041_violin", "gm_042_viola", "gm_043_cello"],
    },
    {
        "name": "钢琴三重奏 (3: 小提琴/大提琴/钢琴)",
        "presets": ["gm_041_violin", "gm_043_cello", "piano"],
    },
    {
        "name": "弦乐四重奏 (4: 小提琴×2/中提琴/大提琴)",
        "presets": ["gm_041_violin", "gm_041_violin", "gm_042_viola", "gm_043_cello"],
    },
    {
        "name": "钢琴五重奏 (5: 钢琴/小提琴×2/中提琴/大提琴)",
        "presets": ["piano", "gm_041_violin", "gm_041_violin", "gm_042_viola", "gm_043_cello"],
    },
    {
        "name": "弦乐五重奏 (5: 小提琴×2/中提琴/大提琴/低音提琴)",
        "presets": ["gm_041_violin", "gm_041_violin", "gm_042_viola", "gm_043_cello", "gm_044_contrabass"],
    },
    {
        "name": "木管五重奏 (5: 长笛/双簧管/降B单簧管/F圆号/巴松)",
        "presets": ["gm_074_flute", "gm_069_oboe", "gm_072_clarinet_bb", "horn_f", "gm_071_bassoon"],
    },
    {
        "name": "铜管五重奏 (5: 降B小号×2/F圆号/长号/大号)",
        "presets": ["trumpet_bb", "trumpet_bb", "horn_f", "gm_058_trombone", "gm_059_tuba"],
    },
    {
        "name": "古典室内管弦乐团 (11: 单管编制)",
        "presets": [
            "gm_074_flute", "gm_069_oboe", "gm_072_clarinet_bb", "gm_071_bassoon",
            "horn_f", "trumpet_bb", "gm_048_timpani",
            "gm_041_violin", "gm_041_violin", "gm_042_viola", "gm_043_cello",
        ],
    },
    {
        "name": "浪漫派双管交响乐团 (16: 标准编制)",
        "presets": [
            "gm_074_flute", "gm_074_flute", "gm_069_oboe", "gm_069_oboe",
            "gm_072_clarinet_bb", "gm_072_clarinet_bb", "gm_071_bassoon", "gm_071_bassoon",
            "horn_f", "horn_f", "trumpet_bb", "trumpet_bb",
            "gm_058_trombone", "gm_059_tuba", "gm_048_timpani",
            "gm_041_violin",
        ],
    },
    {
        "name": "双管交响乐团全编制 (20: 含四部弦乐)",
        "presets": [
            "gm_074_flute", "gm_074_flute", "gm_069_oboe", "gm_069_oboe",
            "gm_072_clarinet_bb", "gm_072_clarinet_bb", "gm_071_bassoon", "gm_071_bassoon",
            "horn_f", "horn_f", "trumpet_bb", "trumpet_bb",
            "gm_058_trombone", "gm_059_tuba", "gm_048_timpani",
            "gm_041_violin", "gm_041_violin", "gm_042_viola", "gm_043_cello", "gm_044_contrabass",
        ],
    },
]


def _load_user_ensembles() -> list[dict]:
    if not USER_ENSEMBLES_FILE.exists():
        return []
    try:
        data = json.loads(USER_ENSEMBLES_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _save_user_ensembles(items: list[dict]) -> None:
    USER_ENSEMBLES_FILE.parent.mkdir(parents=True, exist_ok=True)
    USER_ENSEMBLES_FILE.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")


@app.get("/api/instruments")
def list_instruments() -> JSONResponse:
    return JSONResponse({"groups": INSTRUMENT_GROUPS, "categories": INSTRUMENT_CATEGORIES, "presets": INSTRUMENT_PRESETS})


@app.get("/api/ensembles")
def list_ensembles() -> JSONResponse:
    return JSONResponse({"builtin": CLASSICAL_ENSEMBLES, "custom": _load_user_ensembles()})


@app.post("/api/ensembles")
def save_ensemble(payload: dict = Body(...)) -> JSONResponse:
    name = (payload.get("name") or "").strip()
    presets = [str(x) for x in (payload.get("presets") or []) if x]
    raw_merges = payload.get("merges") or []
    merges = [
        {
            "right_idx": int(m["right_idx"]),
            "left_idx": int(m["left_idx"]),
            "preset": str(m.get("preset") or "piano"),
        }
        for m in raw_merges
        if isinstance(m, dict) and "right_idx" in m and "left_idx" in m
    ]
    perc_indices = sorted({int(i) for i in (payload.get("perc_indices") or []) if int(i) >= 0})
    if not name:
        raise HTTPException(status_code=400, detail="请填写配置名称")
    if not presets:
        raise HTTPException(status_code=400, detail="当前没有可保存的声部配置")
    items = [x for x in _load_user_ensembles() if x.get("name") != name]
    rec: dict = {"name": name, "presets": presets}
    if merges:
        rec["merges"] = merges
    if perc_indices:
        rec["perc_indices"] = perc_indices
    items.append(rec)
    _save_user_ensembles(items)
    return JSONResponse({"ok": True, "custom": items})


@app.delete("/api/ensembles/{name}")
def delete_ensemble(name: str) -> JSONResponse:
    items = [x for x in _load_user_ensembles() if x.get("name") != name]
    _save_user_ensembles(items)
    return JSONResponse({"ok": True, "custom": items})


@app.post("/api/jobs/from-xml")
async def create_job_from_xml(file: UploadFile = File(...)) -> JSONResponse:
    fname = Path(file.filename or "score.musicxml").name
    if not fname.lower().endswith((".musicxml", ".xml")):
        raise HTTPException(status_code=400, detail="请上传 .musicxml 或 .xml 文件")

    job_id = uuid.uuid4().hex[:8]
    job_dir = JOBS_DIR / job_id
    out_dir = job_dir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_xml = out_dir / "merged.raw.musicxml"
    merged_xml = out_dir / "merged.musicxml"
    content = await file.read()
    raw_xml.write_bytes(content)
    merged_xml.write_bytes(content)

    try:
        parts_info = inspect_musicxml_parts(raw_xml)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"MusicXML 解析失败: {exc}") from exc

    if not parts_info:
        raise HTTPException(status_code=400, detail="未在文件中找到 <part> 声部")

    result = {
        "elapsed_sec": 0.0,
        "pages": 0,
        "parts": len(parts_info),
        "measures_per_part": {p["id"]: p["measure_count"] for p in parts_info},
        "global_divisions": 0,
        "slurs_removed": 0,
        "reverted_pos_count": 0,
        "ocr_words_count": 0,
        "text_style_counts": {"tempo": 0, "technique": 0, "expression": 0},
        "extreme_octave_warnings": [],
        "merged_file": "merged.musicxml",
        "page_files": [],
    }
    _JOBS[job_id] = {
        "job_id": job_id,
        "status": "done",
        "done_pages": 0,
        "total_pages": 0,
        "message": f"已直接导入 {fname}",
        "options": {},
        "png_paths": [],
        "uploads": [fname],
        "result": result,
    }
    _save_job_meta(job_id)
    return JSONResponse({"job_id": job_id, "raw_parts": parts_info, "result": result})


@app.get("/api/jobs/{job_id}/parts")
def get_job_parts(job_id: str) -> JSONResponse:
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在")
    if job["status"] != "done" or not job.get("result"):
        raise HTTPException(status_code=409, detail="任务尚未完成")
    out_dir = JOBS_DIR / job_id / "out"
    merged = out_dir / job["result"]["merged_file"]
    raw_backup = out_dir / "merged.raw.musicxml"
    if not raw_backup.exists() and merged.exists():
        shutil.copy2(merged, raw_backup)
    if not raw_backup.exists():
        raise HTTPException(status_code=404, detail="未找到 merged.musicxml")
    return JSONResponse({
        "raw_parts": inspect_musicxml_parts(raw_backup),
        "current_parts": inspect_musicxml_parts(merged),
        "active_mapping": job.get("part_mapping"),
    })


@app.post("/api/jobs/{job_id}/parts")
def update_job_parts(job_id: str, payload: dict = Body(...)) -> JSONResponse:
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在")
    if job["status"] != "done" or not job.get("result"):
        raise HTTPException(status_code=409, detail="任务尚未完成")
    out_dir = JOBS_DIR / job_id / "out"
    merged = out_dir / job["result"]["merged_file"]
    raw_backup = out_dir / "merged.raw.musicxml"
    if not raw_backup.exists() and merged.exists():
        shutil.copy2(merged, raw_backup)
    if not raw_backup.exists():
        raise HTTPException(status_code=404, detail="未找到原始 merged.musicxml")

    items = payload.get("items") or []
    try:
        summary = apply_part_mapping(raw_backup, merged, items)
        fix_unexpected_clefs(merged, None, part_mapping=items)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    job["part_mapping"] = items
    job["protected_tuplet_measures"] = []
    job["dismissed_tuplet_measures"] = []
    job["result"]["parts"] = summary["parts"]
    job["result"]["measures_per_part"] = summary["measures_per_part"]
    _save_job_meta(job_id)
    return JSONResponse({
        "ok": True,
        "summary": summary,
        "result": job["result"],
    })


@app.get("/api/jobs/{job_id}/page-alignment")
def get_job_page_alignment(job_id: str, template_page_no: int | None = None) -> JSONResponse:
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在")
    if job["status"] != "done" or not job.get("result"):
        raise HTTPException(status_code=409, detail="任务尚未完成")
    out_dir = JOBS_DIR / job_id / "out"
    page_files = [out_dir / pf for pf in (job["result"].get("page_files") or []) if (out_dir / pf).exists()]
    if len(page_files) <= 1:
        return JSONResponse({"has_mismatch": False, "template_page_no": 1, "template_parts": [], "pages": []})

    summary = inspect_page_parts_summary(page_files)
    if not summary:
        return JSONResponse({"has_mismatch": False, "template_page_no": 1, "template_parts": [], "pages": []})

    counts = {p["part_count"] for p in summary}
    has_mismatch = len(counts) > 1
    if template_page_no is None:
        saved_tpl = job.get("template_page_no")
        if saved_tpl and any(p["page_no"] == saved_tpl for p in summary):
            template_page_no = saved_tpl
        else:
            template_page_no = int(pick_template_page_entry(summary)["page_no"])

    tpl_page = next((p for p in summary if p["page_no"] == template_page_no), summary[0])
    tpl_parts = tpl_page["parts"]
    saved_align = job.get("page_alignments") or {}

    pages_out = []
    for p in summary:
        pno = p["page_no"]
        s_slots = saved_align.get(str(pno)) or saved_align.get(pno)
        if not s_slots or len(s_slots) != p["part_count"]:
            s_slots = auto_align_page_to_template(tpl_parts, p["parts"])
        pages_out.append({
            "page_no": pno,
            "part_count": p["part_count"],
            "parts": p["parts"],
            "suggested_slots": s_slots,
        })
    return JSONResponse({
        "has_mismatch": has_mismatch,
        "template_page_no": tpl_page["page_no"],
        "template_parts": tpl_parts,
        "pages": pages_out,
    })


@app.post("/api/jobs/{job_id}/page-alignment")
def apply_job_page_alignment(job_id: str, payload: dict = Body(...)) -> JSONResponse:
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在")
    if job["status"] != "done" or not job.get("result"):
        raise HTTPException(status_code=409, detail="任务尚未完成")
    out_dir = JOBS_DIR / job_id / "out"
    page_files = [out_dir / pf for pf in (job["result"].get("page_files") or []) if (out_dir / pf).exists()]
    if not page_files:
        raise HTTPException(status_code=400, detail="没有单页 MusicXML 文件可对齐")

    summary = inspect_page_parts_summary(page_files)
    tpl_no = int(payload.get("template_page_no") or (pick_template_page_entry(summary)["page_no"] if summary else 1))
    tpl_page = next((p for p in summary if p["page_no"] == tpl_no), None)
    if tpl_page is None:
        raise HTTPException(status_code=400, detail=f"无效的基准页码: {tpl_no}")
    n_tpl = tpl_page["part_count"]

    raw_align = payload.get("alignments") or {}
    alignments: dict[int, list[int]] = {}
    page_map = {p["page_no"]: p for p in summary}
    for k, slots in raw_align.items():
        pno = int(k)
        if pno not in page_map:
            continue
        need = page_map[pno]["part_count"]
        raw_list = [int(s) for s in (slots or [])]
        if len(raw_list) != need:
            raise HTTPException(status_code=400, detail=f"第 {pno} 页有 {need} 条声部需要指定归属（当前传入 {len(raw_list)} 条）")
        seen_pos: set[int] = set()
        for s in raw_list:
            if s == -1:
                continue
            if s < 0 or s >= n_tpl:
                raise HTTPException(status_code=400, detail=f"第 {pno} 页目标声部序号越界: {s + 1}")
            if s in seen_pos:
                raise HTTPException(status_code=400, detail=f"第 {pno} 页有多条声部同时指向目标第 {s + 1} 轨，请检查重复选择")
            seen_pos.add(s)
        alignments[pno] = raw_list

    raw_slot_presets = payload.get("slot_presets") or []
    slot_clefs = [get_preset_clefs(str(k)) if k else [] for k in raw_slot_presets] if raw_slot_presets else None

    opts = job.get("options") or {}
    raw_backup = out_dir / "merged.raw.musicxml"
    merged_p = out_dir / job["result"]["merged_file"]
    merge_info = merge_musicxml_pages(
        page_files,
        raw_backup,
        keep_page_breaks=bool(opts.get("keep_page_breaks", False)),
        remove_slurs=bool(opts.get("remove_slurs", False)),
        classify_text_styles=bool(opts.get("classify_text_styles", True)),
        page_alignments=alignments,
        template_page_no=tpl_no,
        slot_clefs=slot_clefs,
        keep_page_time_markers=bool(opts.get("keep_page_time_markers", False)),
    )
    shutil.copy2(raw_backup, merged_p)
    if job.get("part_mapping"):
        try:
            pm_sum = apply_part_mapping(raw_backup, merged_p, job["part_mapping"])
            fix_unexpected_clefs(merged_p, None, part_mapping=job["part_mapping"])
            merge_info["parts"] = pm_sum["parts"]
            merge_info["measures_per_part"] = pm_sum["measures_per_part"]
        except Exception:
            job["part_mapping"] = None

    job["template_page_no"] = tpl_no
    job["page_alignments"] = alignments
    job["protected_tuplet_measures"] = []
    job["dismissed_tuplet_measures"] = []
    job["result"]["parts"] = merge_info["parts"]
    job["result"]["measures_per_part"] = merge_info["measures_per_part"]
    _save_job_meta(job_id)

    return JSONResponse({
        "ok": True,
        "result": job["result"],
        "raw_parts": inspect_musicxml_parts(raw_backup),
    })


@app.get("/api/jobs/{job_id}/part-strips")
def get_job_part_strips(job_id: str, page_no: int | None = None) -> JSONResponse:
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在")
    if job["status"] != "done" or not job.get("result"):
        raise HTTPException(status_code=409, detail="任务尚未完成")

    pngs = [Path(p) for p in (job.get("png_paths") or [])]
    if not pngs:
        return JSONResponse({
            "has_images": False,
            "message": "提示：当前任务为直接导入 XML，没有原图可供裁剪预览。",
            "available_pages": [],
            "page_parts": [],
            "strips": {},
        })

    out_dir = JOBS_DIR / job_id / "out"
    strips_dir = out_dir / "part_strips"
    page_files = [out_dir / pf for pf in (job["result"].get("page_files") or []) if (out_dir / pf).exists()]
    summary = inspect_page_parts_summary(page_files) if page_files else []
    avail = [
        {"page_no": p["page_no"], "part_count": p["part_count"]}
        for p in summary
    ]

    if page_no is not None:
        target_pno = int(page_no)
    elif job.get("template_page_no"):
        target_pno = int(job["template_page_no"])
    elif summary:
        target_pno = int(pick_template_page_entry(summary)["page_no"])
    else:
        target_pno = 1

    target_pno = max(1, min(len(pngs), target_pno))
    png_path = pngs[target_pno - 1]
    opts_d = dict(job.get("options") or {})
    opts = CopistaOptions(**opts_d) if opts_d else CopistaOptions()
    raw_strips = generate_page_part_strips(png_path, strips_dir, opts, page_no=target_pno)

    strips_urls: dict[str, dict[str, str]] = {}
    for pid, rec in raw_strips.items():
        item = {"url": f"/api/jobs/{job_id}/part-strips/{rec['file']}"}
        if "s1_file" in rec and "s2_file" in rec:
            item["s1_url"] = f"/api/jobs/{job_id}/part-strips/{rec['s1_file']}"
            item["s2_url"] = f"/api/jobs/{job_id}/part-strips/{rec['s2_file']}"
        strips_urls[pid] = item

    page_entry = next((p for p in summary if p["page_no"] == target_pno), None)
    tpl_pno = int(job.get("template_page_no") or (pick_template_page_entry(summary)["page_no"] if summary else 1))
    tpl_entry = next((p for p in summary if p["page_no"] == tpl_pno), None)
    saved_align = (job.get("page_alignments") or {})
    cur_slots = saved_align.get(target_pno) or saved_align.get(str(target_pno))
    if cur_slots is None and tpl_entry and page_entry:
        if len(page_entry["parts"]) == len(tpl_entry["parts"]):
            cur_slots = list(range(len(tpl_entry["parts"])))
        else:
            cur_slots = auto_align_page_to_template(tpl_entry["parts"], page_entry["parts"])

    return JSONResponse({
        "has_images": True,
        "page_no": target_pno,
        "template_page_no": tpl_pno,
        "template_parts": tpl_entry["parts"] if tpl_entry else [],
        "suggested_slots": cur_slots or [],
        "available_pages": avail,
        "page_parts": page_entry["parts"] if page_entry else [],
        "strips": strips_urls,
    })


@app.post("/api/jobs/{job_id}/auto-detect-instruments")
def auto_detect_job_instruments(job_id: str) -> JSONResponse:
    from app.instrument_detector import detect_instruments_for_job

    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在")
    if job["status"] != "done" or not job.get("result"):
        raise HTTPException(status_code=409, detail="任务尚未完成")

    pngs = [Path(p) for p in (job.get("png_paths") or [])]
    if not pngs:
        return JSONResponse({
            "has_images": False,
            "message": "当前任务为直接导入 XML，无原图可供文字识别。",
            "suggestions": {},
        })

    out_dir = JOBS_DIR / job_id / "out"
    merged_xml = out_dir / job["result"]["merged_file"]
    raw_backup = out_dir / "merged.raw.musicxml"
    if not raw_backup.exists() and merged_xml.exists():
        shutil.copy2(merged_xml, raw_backup)
    raw_parts = inspect_musicxml_parts(raw_backup) if raw_backup.exists() else []
    page_files = [out_dir / pf for pf in (job["result"].get("page_files") or []) if (out_dir / pf).exists()]
    summary = inspect_page_parts_summary(page_files) if page_files else []
    opts_d = dict(job.get("options") or {})
    opts = CopistaOptions(**opts_d) if opts_d else CopistaOptions()

    res = detect_instruments_for_job(pngs, summary, raw_parts, opts)
    return JSONResponse({"has_images": True, **res})


@app.post("/api/jobs/{job_id}/auto-align-pages")
def auto_align_job_pages(job_id: str, payload: dict = Body(...)) -> JSONResponse:
    from app.instrument_detector import auto_align_pages_to_targets

    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在")
    if job["status"] != "done" or not job.get("result"):
        raise HTTPException(status_code=409, detail="任务尚未完成")

    pngs = [Path(p) for p in (job.get("png_paths") or [])]
    if not pngs:
        raise HTTPException(status_code=400, detail="当前任务为直接导入 XML，无原图可供匹配")

    out_dir = JOBS_DIR / job_id / "out"
    page_files = [out_dir / pf for pf in (job["result"].get("page_files") or []) if (out_dir / pf).exists()]
    summary = inspect_page_parts_summary(page_files) if page_files else []
    scope = payload.get("scope", "page")
    if scope == "all":
        target_pnos = [int(p["page_no"]) for p in summary if p.get("part_count", 0) > 0]
    else:
        target_pnos = [int(payload.get("page_no", 1))]

    target_slots = list(payload.get("targets") or [])
    opts_d = dict(job.get("options") or {})
    opts = CopistaOptions(**opts_d) if opts_d else CopistaOptions()

    alignments = auto_align_pages_to_targets(pngs, summary, target_slots, target_pnos, opts)
    return JSONResponse({
        "ok": True,
        "alignments": {str(k): v for k, v in alignments.items()},
    })


@app.get("/api/jobs/{job_id}/part-strips/{filename}")
def get_part_strip_image(job_id: str, filename: str) -> FileResponse:
    safe_name = Path(filename).name
    fpath = JOBS_DIR / job_id / "out" / "part_strips" / safe_name
    if not fpath.exists():
        raise HTTPException(status_code=404, detail="截图不存在")
    return FileResponse(fpath, media_type="image/jpeg")


@app.get("/api/jobs/{job_id}/pages")
def get_job_pages(job_id: str) -> JSONResponse:
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在")
    pngs = job.get("png_paths") or []
    return JSONResponse({
        "status": job["status"],
        "total_pages": len(pngs),
        "pages": [
            {"page_no": i, "url": f"/api/jobs/{job_id}/pages/{i}/image"}
            for i in range(1, len(pngs) + 1)
        ],
        "split_lines": (job.get("options") or {}).get("split_lines") or {},
        "percussion_bands": (job.get("options") or {}).get("percussion_bands") or {},
        "split_lines_notes_only": bool((job.get("options") or {}).get("split_lines_notes_only", True)),
        "preprocess_enabled": bool((job.get("options") or {}).get("enable_preprocess", False)),
    })


@app.get("/api/jobs/{job_id}/pages/{page_no}/image")
def get_job_page_image(job_id: str, page_no: int) -> FileResponse:
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在")
    pngs = job.get("png_paths") or []
    if page_no < 1 or page_no > len(pngs):
        raise HTTPException(status_code=404, detail="页码超出范围")
    p = Path(pngs[page_no - 1])
    if not p.exists():
        raise HTTPException(status_code=404, detail="页面图像不存在")
    return FileResponse(p)


@app.post("/api/jobs/{job_id}/split-lines")
def update_job_split_lines(job_id: str, payload: dict = Body(...)) -> JSONResponse:
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在")
    if job["status"] in ("queued", "running"):
        raise HTTPException(status_code=409, detail="当前任务仍在运行")
    det_key = "2m" if (job.get("options") or {}).get("detector") == "2m" else "28m"
    if err := _check_weights_or_409(det_key):
        return err
    png_paths = [Path(p) for p in (job.get("png_paths") or [])]
    if not png_paths:
        raise HTTPException(status_code=400, detail="当前任务没有可重算的乐谱图片（直接导入 XML 的任务无原图）")

    raw_map = payload.get("split_lines") or {}
    new_lines: dict[int, list[dict[str, float]]] = {}
    for k, arr in raw_map.items():
        pno = int(k)
        if pno < 1 or pno > len(png_paths):
            continue
        cleaned = []
        for ln in (arr or []):
            x0 = max(0.0, min(1.0, float(ln["x0"])))
            x1 = max(0.0, min(1.0, float(ln["x1"])))
            y = max(0.0, min(1.0, float(ln["y"])))
            if abs(x1 - x0) >= 0.01:
                cleaned.append({"x0": min(x0, x1), "x1": max(x0, x1), "y": y})
        if cleaned:
            new_lines[pno] = cleaned

    raw_pbands = payload.get("percussion_bands")
    new_pbands: dict[int, list[dict[str, float]]] | None = None
    if raw_pbands is not None:
        new_pbands = {}
        for k, arr in (raw_pbands or {}).items():
            pno = int(k)
            if pno < 1 or pno > len(png_paths):
                continue
            cleaned_b = []
            for b in (arr or []):
                x0 = max(0.0, min(1.0, float(b.get("x0", 0.0))))
                x1 = max(0.0, min(1.0, float(b.get("x1", 1.0))))
                y0 = max(0.0, min(1.0, float(b["y0"])))
                y1 = max(0.0, min(1.0, float(b["y1"])))
                if abs(y1 - y0) >= 0.005 and abs(x1 - x0) >= 0.01:
                    cleaned_b.append({"x0": min(x0, x1), "y0": min(y0, y1), "x1": max(x0, x1), "y1": max(y0, y1)})
            if cleaned_b:
                new_pbands[pno] = cleaned_b

    old_raw = (job.get("options") or {}).get("split_lines") or {}
    old_lines: dict[int, list[dict[str, float]]] = {int(k): v for k, v in old_raw.items() if v}
    old_pb_raw = (job.get("options") or {}).get("percussion_bands") or {}
    old_pbands: dict[int, list[dict[str, float]]] = {int(k): v for k, v in old_pb_raw.items() if v}
    old_notes_only = bool((job.get("options") or {}).get("split_lines_notes_only", True))
    notes_only = bool(payload.get("split_lines_notes_only", old_notes_only))
    start_run = bool(payload.get("start_run", False))

    opts_dict = dict(job.get("options") or {})
    opts_dict["split_lines"] = new_lines
    if new_pbands is not None:
        opts_dict["percussion_bands"] = new_pbands
    opts_dict["split_lines_notes_only"] = notes_only
    opts = CopistaOptions(**opts_dict)
    job["options"] = asdict(opts)

    # If job is only prepared (not yet recognized), either just save lines or start full recognition
    if job["status"] == "prepared":
        _save_job_meta(job_id)
        if not start_run:
            return JSONResponse({"ok": True, "changed_pages": [], "restarted": False, "saved": True})
        job["status"] = "queued"
        job["done_pages"] = 0
        job["total_pages"] = len(png_paths)
        job["message"] = "正在按划线开始全曲识别..."
        job["result"] = None
        out_dir = JOBS_DIR / job_id / "out"
        threading.Thread(
            target=_run_job_thread,
            args=(job_id, png_paths, out_dir, opts, None),
            daemon=True,
        ).start()
        return JSONResponse({"ok": True, "changed_pages": list(range(1, len(png_paths) + 1)), "restarted": True})

    if notes_only != old_notes_only:
        changed_pages = {pno for pno in range(1, len(png_paths) + 1) if new_lines.get(pno) or old_lines.get(pno)}
    else:
        changed_pages = {
            pno for pno in range(1, len(png_paths) + 1)
            if new_lines.get(pno, []) != old_lines.get(pno, [])
            or (new_pbands is not None and new_pbands.get(pno, []) != old_pbands.get(pno, []))
        }

    # Unconditional recompute when triggered from the UI button even if lines didn't change
    if not changed_pages:
        cur_pno = payload.get("current_page")
        if cur_pno is not None and 1 <= int(cur_pno) <= len(png_paths):
            changed_pages = {int(cur_pno)}
        else:
            changed_pages = set(range(1, len(png_paths) + 1))

    job["status"] = "queued"
    job["done_pages"] = 0
    job["total_pages"] = len(png_paths)
    job["message"] = f"正在按划线重算第 {sorted(changed_pages)} 页..."
    job["result"] = None

    out_dir = JOBS_DIR / job_id / "out"
    threading.Thread(
        target=_run_job_thread,
        args=(job_id, png_paths, out_dir, opts, changed_pages),
        daemon=True,
    ).start()

    return JSONResponse({"ok": True, "changed_pages": sorted(changed_pages), "restarted": True})


@app.post("/api/jobs/{job_id}/suggest-lines")
def suggest_job_split_lines(job_id: str, payload: dict = Body(...)) -> JSONResponse:
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在")
    png_paths = [Path(p) for p in (job.get("png_paths") or [])]
    if not png_paths:
        raise HTTPException(status_code=400, detail="当前任务没有可分析的乐谱图像")

    scope = payload.get("scope", "page")
    merge_ov = bool((job.get("options") or {}).get("merge_overlapping_staves", True))
    if scope == "all":
        target_pages = list(range(1, len(png_paths) + 1))
    elif scope == "range":
        range_spec = str(payload.get("page_range") or "").strip()
        if not range_spec:
            target_pages = list(range(1, len(png_paths) + 1))
        else:
            parsed = parse_page_range(range_spec, len(png_paths))
            if not parsed:
                raise HTTPException(status_code=400, detail="页码范围格式无效或超出总页数")
            target_pages = sorted(parsed)
    else:
        pno = int(payload.get("page_no", 1))
        if pno < 1 or pno > len(png_paths):
            raise HTTPException(status_code=400, detail="页码超出范围")
        target_pages = [pno]

    auto_perc = bool(payload.get("auto_percussion", False))
    req_pbands = payload.get("percussion_bands") or {}
    suggested: dict[str, list[dict[str, float]]] = {}
    boxes_out: dict[str, list[dict[str, float]]] = {}
    for pno in target_pages:
        pboxes = list(req_pbands.get(str(pno)) or req_pbands.get(pno) or [])
        if auto_perc:
            pboxes = suggest_percussion_boxes_for_page(png_paths[pno - 1])
            boxes_out[str(pno)] = pboxes
        suggested[str(pno)] = suggest_split_lines_for_page(
            png_paths[pno - 1],
            merge_overlapping_staves=merge_ov,
            percussion_boxes=pboxes or None,
        )
    return JSONResponse({"ok": True, "suggested": suggested, "boxes": boxes_out})


@app.post("/api/jobs/{job_id}/suggest-percussion")
def suggest_job_percussion(job_id: str, payload: dict = Body(...)) -> JSONResponse:
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在")
    png_paths = [Path(p) for p in (job.get("png_paths") or [])]
    if not png_paths:
        raise HTTPException(status_code=400, detail="当前任务没有可分析的乐谱图像")

    scope = payload.get("scope", "page")
    if scope == "all":
        target_pages = list(range(1, len(png_paths) + 1))
    else:
        pno = int(payload.get("page_no", 1))
        if pno < 1 or pno > len(png_paths):
            raise HTTPException(status_code=400, detail="页码超出范围")
        target_pages = [pno]

    boxes: dict[str, list[dict[str, float]]] = {}
    for pno in target_pages:
        boxes[str(pno)] = suggest_percussion_boxes_for_page(png_paths[pno - 1])
    return JSONResponse({"ok": True, "boxes": boxes})


@app.get("/api/jobs/{job_id}/files/{filename}")
def download_file(job_id: str, filename: str) -> FileResponse:
    safe_name = Path(filename).name
    target = JOBS_DIR / job_id / "out" / safe_name
    if not target.exists():
        raise HTTPException(status_code=404, detail="文件不存在")
    return FileResponse(target, filename=safe_name, media_type="application/vnd.recordare.musicxml+xml")


def _locate_global_measure(page_files: list[Path], global_measure_idx: int) -> tuple[int, Path, int] | None:
    import re as _re
    import xml.etree.ElementTree as ET

    acc = 0
    for pf in sorted(page_files):
        m_pno = _re.search(r"page_(\d+)\.musicxml$", pf.name)
        pno = int(m_pno.group(1)) if m_pno else 1
        try:
            root = ET.parse(pf).getroot()
            first_part = root.find("part")
            cnt = len(first_part.findall("measure")) if first_part is not None else 0
        except Exception:
            cnt = 0
        if cnt <= 0:
            continue
        if global_measure_idx <= acc + cnt:
            return (pno, pf, global_measure_idx - acc)
        acc += cnt
    return None


def _extract_measure_context_xml(merged_xml_path: Path, part_id: str, measure_idx: int) -> str:
    import xml.etree.ElementTree as ET

    if not merged_xml_path.exists():
        return ""
    try:
        root = ET.parse(merged_xml_path).getroot()
        target_part = None
        for p in root.findall("part"):
            if p.get("id") == part_id:
                target_part = p
                break
        if target_part is None:
            parts = root.findall("part")
            if parts:
                target_part = parts[0]
        if target_part is None:
            return ""
        measures = target_part.findall("measure")
        lo = max(0, measure_idx - 2)
        hi = min(len(measures), measure_idx + 1)
        snippets = [ET.tostring(measures[i], encoding="unicode") for i in range(lo, hi)]
        return "\n".join(snippets)
    except Exception:
        return ""


def _resolve_page_part_for_mark(job: dict[str, Any], part_id: str, staff_no: int, page_no: int, fallback_staff_idx: int) -> tuple[int, int]:
    """Map merged (part_id, staff_no) back through part_mapping and page_alignments to (page_part_idx, staff_no_in_part)."""
    import re as _re

    raw_idx = None
    raw_staff_no = staff_no
    part_mapping = job.get("part_mapping") or []
    m_pid = _re.match(r"^P(\d+)$", part_id or "")
    merged_idx = (int(m_pid.group(1)) - 1) if m_pid else -1
    if part_mapping and 0 <= merged_idx < len(part_mapping):
        srcs = list(part_mapping[merged_idx].get("source_parts") or [])
        if srcs:
            src_ref = srcs[min(max(0, staff_no - 1), len(srcs) - 1)]
            m_ref = _re.match(r"^P(\d+)(?::s(\d+))?$", str(src_ref))
            if m_ref:
                raw_idx = int(m_ref.group(1)) - 1
                if m_ref.group(2):
                    raw_staff_no = int(m_ref.group(2))
                elif len(srcs) > 1:
                    raw_staff_no = 1
    elif merged_idx >= 0:
        raw_idx = merged_idx

    if raw_idx is None:
        raw_idx = max(0, fallback_staff_idx - 1)

    alignments = job.get("page_alignments") or {}
    slots = alignments.get(page_no) or alignments.get(str(page_no))
    if isinstance(slots, list):
        for p_i, s_val in enumerate(slots):
            if int(s_val) == raw_idx:
                return (p_i, raw_staff_no)

    # Match directly by initial-scan y0 positioning point from page_XXX.layout.json when page part count differs
    try:
        job_id = str(job.get("job_id") or "")
        if job_id:
            out_dir = JOBS_DIR / job_id / "out"
            page_files = [out_dir / pf for pf in ((job.get("result") or {}).get("page_files") or []) if (out_dir / pf).exists()]
            target_lay = out_dir / f"page_{page_no:03d}.layout.json"
            if page_files and target_lay.exists():
                # Find template page layout (the page with the maximum part count, typically page_001)
                best_tpl_lay = None
                best_cnt = -1
                for pf in page_files:
                    lp = pf.with_suffix(".layout.json")
                    if lp.exists():
                        ld = json.loads(lp.read_text(encoding="utf-8"))
                        pts = ((ld.get("systems") or [{}])[0]).get("parts") or []
                        if len(pts) > best_cnt:
                            best_cnt = len(pts)
                            best_tpl_lay = ld
                tgt_ld = json.loads(target_lay.read_text(encoding="utf-8"))
                tgt_pts = ((tgt_ld.get("systems") or [{}])[0]).get("parts") or []
                if best_tpl_lay and tgt_pts and len(tgt_pts) != best_cnt:
                    tpl_pts = ((best_tpl_lay.get("systems") or [{}])[0]).get("parts") or []

                    def _sys_ynorms(pts_list: list[dict]) -> dict[int, float]:
                        raw: dict[int, float] = {}
                        for i_p, p_d in enumerate(pts_list):
                            sts = p_d.get("staves") or []
                            if sts:
                                raw[int(p_d.get("part_idx", i_p))] = 0.5 * (float(sts[0]["y0"]) + float(sts[-1]["y1"]))
                        if not raw:
                            return {}
                        ymin = min(raw.values())
                        yspan = max(1.0, max(raw.values()) - ymin)
                        return {k: (v - ymin) / yspan for k, v in raw.items()}

                    tpl_yn = _sys_ynorms(tpl_pts)
                    tgt_yn = _sys_ynorms(tgt_pts)
                    if raw_idx in tpl_yn and tgt_yn:
                        t_ynorm = tpl_yn[raw_idx]
                        best_p_i, best_yn = min(tgt_yn.items(), key=lambda kv: abs(kv[1] - t_ynorm))
                        if abs(best_yn - t_ynorm) <= 0.022:
                            return (best_p_i, raw_staff_no)
    except Exception:
        pass

    return (raw_idx, raw_staff_no)


@app.post("/api/jobs/{job_id}/marks")
def save_and_crop_job_marks(job_id: str, payload: dict = Body(...)) -> JSONResponse:
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在")
    if job["status"] != "done" or not job.get("result"):
        raise HTTPException(status_code=409, detail="任务尚未完成")

    marks_in = payload.get("marks") or []
    if not marks_in:
        raise HTTPException(status_code=400, detail="没有需要提交的标记")

    out_dir = JOBS_DIR / job_id / "out"
    crops_dir = out_dir / "mark_crops"
    strips_dir = out_dir / "part_strips"
    crops_dir.mkdir(parents=True, exist_ok=True)
    merged_xml = out_dir / job["result"]["merged_file"]
    page_files = [out_dir / pf for pf in (job["result"].get("page_files") or []) if (out_dir / pf).exists()]
    png_paths = [Path(p) for p in (job.get("png_paths") or [])]
    opts_d = dict(job.get("options") or {})
    opts = CopistaOptions(**opts_d) if opts_d else CopistaOptions()

    saved_marks: list[dict[str, Any]] = []
    for item in marks_in:
        m_idx = int(item.get("measureIndex", 1))
        s_idx = int(item.get("staffIndex", 1))
        part_id = str(item.get("partId") or "")
        staff_no = int(item.get("staffNo", 1))
        label = str(item.get("label") or f"声部行 {s_idx}")

        loc = _locate_global_measure(page_files, m_idx)
        crop_info: dict[str, Any] = {}
        crop_file = ""
        crop_url = ""
        page_no = 1
        local_m = m_idx
        if loc is not None:
            page_no, page_xml, local_m = loc
            if 1 <= page_no <= len(png_paths) and png_paths[page_no - 1].exists():
                page_part_idx, raw_staff_no = _resolve_page_part_for_mark(job, part_id, staff_no, page_no, s_idx)
                crop_file = f"m{m_idx:04d}_s{s_idx:02d}_p{page_no:03d}.png"
                crop_path = crops_dir / crop_file
                crop_info = crop_measure_from_page(
                    png_paths[page_no - 1],
                    page_xml,
                    crop_path,
                    opts,
                    page_no=page_no,
                    local_measure_idx=local_m,
                    page_part_idx=page_part_idx,
                    staff_no_in_part=raw_staff_no,
                    strips_dir=strips_dir,
                )
                crop_url = f"/api/jobs/{job_id}/mark-crops/{crop_file}?t={int(time.time())}"

        context_xml = _extract_measure_context_xml(merged_xml, part_id, m_idx)
        saved_marks.append({
            "measure_index": m_idx,
            "staff_index": s_idx,
            "part_id": part_id,
            "staff_no": staff_no,
            "label": label,
            "page_no": page_no,
            "local_measure": local_m,
            "crop_file": crop_file,
            "crop_path": str(crops_dir / crop_file) if crop_file else "",
            "crop_url": crop_url,
            "crop_box": crop_info,
            "context_xml": context_xml,
        })

    marks_json_path = out_dir / "marks.json"
    marks_json_path.write_text(
        json.dumps({"job_id": job_id, "updated_at": time.time(), "marks": saved_marks}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return JSONResponse({"ok": True, "marks": saved_marks, "marks_file": str(marks_json_path)})


@app.get("/api/jobs/{job_id}/mark-crops/{filename}")
def get_mark_crop_image(job_id: str, filename: str) -> FileResponse:
    safe_name = Path(filename).name
    fpath = JOBS_DIR / job_id / "out" / "mark_crops" / safe_name
    if not fpath.exists():
        raise HTTPException(status_code=404, detail="裁切小图不存在")
    return FileResponse(fpath, media_type="image/png")


_RESCAN_PROGRESS: dict[str, dict[str, Any]] = {}


@app.get("/api/jobs/{job_id}/marks/rescan/status")
def get_rescan_status(job_id: str) -> JSONResponse:
    return JSONResponse(_RESCAN_PROGRESS.get(job_id) or {"running": False, "done": 0, "total": 0, "message": ""})


@app.post("/api/jobs/{job_id}/marks/rescan")
def rescan_job_marks(job_id: str, payload: dict = Body(...)) -> JSONResponse:
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在")
    if job["status"] != "done" or not job.get("result"):
        raise HTTPException(status_code=409, detail="任务尚未完成")

    marks_in = payload.get("marks") or []
    if not marks_in:
        raise HTTPException(status_code=400, detail="没有需要重扫的标记")

    out_dir = JOBS_DIR / job_id / "out"
    merged_xml = out_dir / job["result"]["merged_file"]
    prev_xml = out_dir / "merged.prev.musicxml"
    page_files = [out_dir / pf for pf in (job["result"].get("page_files") or []) if (out_dir / pf).exists()]
    png_paths = [Path(p) for p in (job.get("png_paths") or [])]
    opts_d = dict(job.get("options") or {})
    opts = CopistaOptions(**opts_d) if opts_d else CopistaOptions()

    # Detect which parts in merged_xml are 2-staff grand staves
    grand_part_ids: set[str] = set()
    try:
        import xml.etree.ElementTree as _ET

        _root = _ET.parse(merged_xml).getroot()
        for _p in _root.findall("part"):
            for _m in _p.findall("measure")[:3]:
                _st = _m.find("attributes/staves")
                if _st is not None and _st.text and _st.text.strip().isdigit() and int(_st.text.strip()) >= 2:
                    grand_part_ids.add(_p.get("id") or "")
                    break
    except Exception:
        pass

    # Group marks by (page_no, sys_idx, part_id[, staff_no]) so grand-staff marks scan once as a 2-staff pair
    groups: dict[tuple[int, int, str, int], dict[str, Any]] = {}
    skipped: list[str] = []

    for item in marks_in:
        m_idx = int(item.get("measureIndex", 1))
        s_idx = int(item.get("staffIndex", 1))
        part_id = str(item.get("partId") or "")
        staff_no = int(item.get("staffNo", 1))
        label = str(item.get("label") or f"声部行 {s_idx}")

        loc = _locate_global_measure(page_files, m_idx)
        if loc is None:
            skipped.append(f"第 {m_idx} 小节未能定位到原始单页")
            continue
        page_no, page_xml, local_m = loc
        if not (1 <= page_no <= len(png_paths)) or not png_paths[page_no - 1].exists():
            skipped.append(f"第 {m_idx} 小节所属第 {page_no} 页原图缺失")
            continue

        sys_counts = _parse_page_system_breakdown(page_xml)
        sys_idx = 0
        m_in_sys = local_m
        expected_sys_measures = max(1, sum(sys_counts) if sys_counts else local_m)
        if sys_counts:
            rem = max(0, local_m - 1)
            for idx, cnt in enumerate(sys_counts):
                if rem < cnt or idx == len(sys_counts) - 1:
                    sys_idx = idx
                    m_in_sys = min(rem, max(0, cnt - 1)) + 1
                    expected_sys_measures = max(1, cnt)
                    break
                rem -= cnt

        sys_start_global_m = m_idx - m_in_sys + 1
        is_grand = part_id in grand_part_ids
        if is_grand:
            page_part_idx, raw_staff_no = _resolve_page_part_for_mark(job, part_id, 1, page_no, s_idx)
            page_part_idx_2, _ = _resolve_page_part_for_mark(job, part_id, 2, page_no, s_idx)
            gk = (page_no, sys_idx, part_id or f"S{s_idx}", 0)
        else:
            page_part_idx, raw_staff_no = _resolve_page_part_for_mark(job, part_id, staff_no, page_no, s_idx)
            page_part_idx_2 = None
            gk = (page_no, sys_idx, part_id or f"S{s_idx}", staff_no)

        if gk not in groups:
            groups[gk] = {
                "page_no": page_no,
                "page_xml": page_xml,
                "png_path": png_paths[page_no - 1],
                "sys_idx": sys_idx,
                "sys_start_global_m": sys_start_global_m,
                "expected_sys_measures": expected_sys_measures,
                "page_part_idx": page_part_idx,
                "page_part_idx_2": page_part_idx_2 if (page_part_idx_2 is not None and page_part_idx_2 != page_part_idx) else None,
                "raw_staff_no": raw_staff_no,
                "part_id": part_id or f"P{s_idx}",
                "staff_no": staff_no,
                "is_grand": is_grand,
                "label": label,
                "pairs": [],
                "marked_staves": set(),
            }
        groups[gk]["pairs"].append((m_idx, m_in_sys, staff_no))
        groups[gk]["marked_staves"].add(staff_no)

    rescan_scope = str(payload.get("rescan_scope") or "marked").strip().lower()
    if rescan_scope == "row":
        # Protect user-calibrated tuplet measures (both recorded in job_meta and clean >=5-note tuplets in merged_xml)
        protected_tuplet_keys: set[tuple[str, int, int]] = set()
        for pk in (job.get("protected_tuplet_measures") or []):
            if isinstance(pk, (list, tuple)) and len(pk) >= 3:
                protected_tuplet_keys.add((str(pk[0]), int(pk[1]), int(pk[2])))
        if merged_xml.exists():
            try:
                import xml.etree.ElementTree as _ET2
                _mr = _ET2.parse(merged_xml).getroot()
                for _p in _mr.findall("part"):
                    _pid = _p.get("id") or ""
                    for _mi, _m in enumerate(_p.findall("measure"), start=1):
                        _by_st: dict[int, set[tuple[int, int]]] = {}
                        for _n in _m.findall("note"):
                            _tm = _n.find("time-modification")
                            if _tm is None:
                                continue
                            _a = (_tm.findtext("actual-notes") or "").strip()
                            _nm = (_tm.findtext("normal-notes") or "").strip()
                            if _a.isdigit() and _nm.isdigit() and int(_a) >= 5:
                                _st_t = (_n.findtext("staff") or "1").strip()
                                _sn = int(_st_t) if _st_t.isdigit() else 1
                                _by_st.setdefault(_sn, set()).add((int(_a), int(_nm)))
                        for _sn, _ratios in _by_st.items():
                            # Only auto-protect clean, non-mixed irregular tuplets (single ratio like 7:4)
                            if len(_ratios) == 1:
                                protected_tuplet_keys.add((_pid, _sn, _mi))
            except Exception:
                pass

        empty_gks: list[Any] = []
        for gk, g in groups.items():
            explicit_marked = {(p[0], p[2]) for p in g["pairs"]}
            start_gm = g["sys_start_global_m"]
            cnt = g["expected_sys_measures"]
            staves_to_patch = sorted(g["marked_staves"]) or [g["staff_no"]]
            full_pairs: list[tuple[int, int, int]] = []
            for st_n in staves_to_patch:
                for k in range(1, cnt + 1):
                    gm = start_gm + k - 1
                    if (g["part_id"], st_n, gm) in protected_tuplet_keys and (gm, st_n) not in explicit_marked:
                        skipped.append(f"{g['label']} 第 {gm} 小节（已保护连音，跳过整行覆盖）")
                        continue
                    full_pairs.append((gm, k, st_n))
            g["pairs"] = full_pairs
            if not full_pairs:
                empty_gks.append(gk)
        for gk in empty_gks:
            groups.pop(gk, None)

    if merged_xml.exists() and groups:
        shutil.copy2(merged_xml, prev_xml)

    updated_all: list[dict[str, Any]] = []
    strips_out: list[dict[str, Any]] = []
    work_dir = out_dir / "mark_crops"
    strip_workers = max(1, min(8, int(payload.get("strip_workers", 1) or 1)))
    group_items = list(groups.items())
    rescan_results: dict[Any, dict[str, Any]] = {}
    total_groups = len(group_items)
    done_groups = 0
    _RESCAN_PROGRESS[job_id] = {
        "running": True,
        "done": 0,
        "total": total_groups,
        "message": f"准备重扫（共 {total_groups} 个条带）...",
    }

    try:
        if strip_workers <= 1 or total_groups <= 1:
            for gk, g in group_items:
                _RESCAN_PROGRESS[job_id] = {
                    "running": True,
                    "done": done_groups,
                    "total": total_groups,
                    "message": f"正在重扫 {done_groups + 1} / {total_groups}：{g['label']}（第 {g['page_no']} 页）",
                }
                try:
                    exp_ts = (
                        extract_merged_time_sigs(
                            merged_xml,
                            g["part_id"],
                            g["sys_start_global_m"],
                            g["expected_sys_measures"],
                        )
                        if (g["is_grand"] and merged_xml.exists())
                        else None
                    )
                    rescan_results[gk] = rescan_single_staff_strip(
                        png_path=g["png_path"],
                        page_xml_path=g["page_xml"],
                        opts=opts,
                        page_no=g["page_no"],
                        sys_idx=g["sys_idx"],
                        page_part_idx=g["page_part_idx"],
                        staff_no_in_part=g["raw_staff_no"],
                        work_dir=work_dir,
                        is_grand_staff=g["is_grand"],
                        page_part_idx_2=g["page_part_idx_2"],
                        expected_time_sigs=exp_ts,
                    )
                except Exception as exc:
                    skipped.append(f"{g['label']}（第 {g['page_no']} 页）重扫失败: {exc}")
                done_groups += 1
                _RESCAN_PROGRESS[job_id] = {
                    "running": True,
                    "done": done_groups,
                    "total": total_groups,
                    "message": f"已完成 {done_groups} / {total_groups}：{g['label']}（第 {g['page_no']} 页）",
                }
        else:
            import concurrent.futures
            import multiprocessing

            use_w = min(strip_workers, total_groups)
            threads_per = max(1, min(3, (multiprocessing.cpu_count() or 6) // use_w))
            opts_dict = asdict(opts)
            mp_ctx = multiprocessing.get_context("spawn")
            _RESCAN_PROGRESS[job_id] = {
                "running": True,
                "done": 0,
                "total": total_groups,
                "message": f"正在 {use_w} 路并行重扫 0 / {total_groups}...",
            }
            with concurrent.futures.ProcessPoolExecutor(max_workers=use_w, mp_context=mp_ctx) as pool:
                fut_map = {
                    pool.submit(
                        _mp_rescan_single_strip,
                        {
                            "gk": gk,
                            "png_path": str(g["png_path"]),
                            "page_xml_path": str(g["page_xml"]),
                            "opts": opts_dict,
                            "page_no": g["page_no"],
                            "sys_idx": g["sys_idx"],
                            "page_part_idx": g["page_part_idx"],
                            "staff_no_in_part": g["raw_staff_no"],
                            "work_dir": str(work_dir),
                            "is_grand_staff": g["is_grand"],
                            "page_part_idx_2": g["page_part_idx_2"],
                            "expected_time_sigs": (
                                extract_merged_time_sigs(
                                    merged_xml,
                                    g["part_id"],
                                    g["sys_start_global_m"],
                                    g["expected_sys_measures"],
                                )
                                if (g["is_grand"] and merged_xml.exists())
                                else None
                            ),
                            "threads": threads_per,
                        },
                    ): (gk, g)
                    for gk, g in group_items
                }
                for fut in concurrent.futures.as_completed(fut_map):
                    gk, g = fut_map[fut]
                    try:
                        out = fut.result()
                        rescan_results[out["gk"]] = out["res"]
                    except Exception as exc:
                        skipped.append(f"{g['label']}（第 {g['page_no']} 页）重扫失败: {exc}")
                    done_groups += 1
                    _RESCAN_PROGRESS[job_id] = {
                        "running": True,
                        "done": done_groups,
                        "total": total_groups,
                        "message": f"并行重扫 {done_groups} / {total_groups}：刚完成 {g['label']}（第 {g['page_no']} 页）",
                    }

        _RESCAN_PROGRESS[job_id] = {
            "running": True,
            "done": total_groups,
            "total": total_groups,
            "message": "正在局部写回 MusicXML...",
        }
        for gk, g in group_items:
            res = rescan_results.get(gk)
            if not res:
                continue
            try:
                strip_file = res.get("strip_file") or ""
                if strip_file:
                    strips_out.append({
                        "label": g["label"],
                        "page_no": g["page_no"],
                        "sys_idx": res.get("sys_idx", g["sys_idx"] + 1),
                        "measures": [p[0] for p in g["pairs"]],
                        "strip_file": strip_file,
                        "strip_url": f"/api/jobs/{job_id}/mark-crops/{strip_file}?t={int(time.time())}",
                    })
                upd, skp = patch_merged_measures_from_strip(
                    merged_xml_path=merged_xml,
                    strip_xml_str=res["strip_xml"],
                    part_id=g["part_id"],
                    staff_no=g["staff_no"],
                    measure_pairs=g["pairs"],
                    expected_sys_measures=g["expected_sys_measures"],
                )
                for m_num in upd:
                    updated_all.append({"measure_index": m_num, "label": g["label"], "page_no": g["page_no"]})
                skipped.extend(skp)
            except Exception as exc:
                skipped.append(f"{g['label']}（第 {g['page_no']} 页）写回失败: {exc}")
    finally:
        _RESCAN_PROGRESS[job_id] = {
            "running": False,
            "done": total_groups,
            "total": total_groups,
            "message": "",
        }

    if updated_all:
        try:
            fix_unexpected_clefs(merged_xml, None, part_mapping=job.get("part_mapping"))
        except Exception:
            pass
        # Clear dismissed & overwritten protected tuplet records on the rescanned rows/measures
        rescanned_row_keys: set[tuple[str, int]] = set()
        overwritten_m_keys: set[tuple[str, int, int]] = set()
        for g in groups.values():
            pid_g = str(g.get("part_id") or "")
            start_gm = int(g.get("sys_start_global_m") or 1)
            cnt_gm = int(g.get("expected_sys_measures") or 1)
            for m_no in range(start_gm, start_gm + cnt_gm):
                rescanned_row_keys.add((pid_g, m_no))
            for gm_p, _lm_p, st_p in (g.get("pairs") or []):
                overwritten_m_keys.add((pid_g, int(st_p), int(gm_p)))
        job["dismissed_tuplet_measures"] = [
            x for x in (job.get("dismissed_tuplet_measures") or [])
            if not (isinstance(x, (list, tuple)) and len(x) >= 3 and (str(x[0]), int(x[2])) in rescanned_row_keys)
        ]
        job["protected_tuplet_measures"] = [
            x for x in (job.get("protected_tuplet_measures") or [])
            if not (isinstance(x, (list, tuple)) and len(x) >= 3 and (str(x[0]), int(x[1]), int(x[2])) in overwritten_m_keys)
        ]
        _save_job_meta(job_id)

    return JSONResponse({
        "ok": True,
        "updated": updated_all,
        "updated_count": len(updated_all),
        "skipped": skipped,
        "strips": strips_out,
        "has_undo": prev_xml.exists(),
    })


@app.post("/api/jobs/{job_id}/marks/undo")
def undo_job_marks_rescan(job_id: str) -> JSONResponse:
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在")
    if job["status"] != "done" or not job.get("result"):
        raise HTTPException(status_code=409, detail="任务尚未完成")

    out_dir = JOBS_DIR / job_id / "out"
    merged_xml = out_dir / job["result"]["merged_file"]
    prev_xml = out_dir / "merged.prev.musicxml"
    if not prev_xml.exists():
        raise HTTPException(status_code=404, detail="没有可撤销的纠错备份")
    shutil.copy2(prev_xml, merged_xml)
    prev_xml.unlink(missing_ok=True)
    return JSONResponse({"ok": True, "has_undo": False})


@app.get("/api/jobs/{job_id}/analyze")
def analyze_job_score(job_id: str) -> JSONResponse:
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在")
    if job["status"] != "done" or not job.get("result"):
        raise HTTPException(status_code=409, detail="任务尚未完成")

    out_dir = JOBS_DIR / job_id / "out"
    merged_xml = out_dir / job["result"]["merged_file"]
    page_files = [out_dir / pf for pf in (job["result"].get("page_files") or []) if (out_dir / pf).exists()]
    page_ranges: list[tuple[int, int]] = []
    cursor_m = 1
    for pf in page_files:
        cnt = sum(_parse_page_system_breakdown(pf) or [])
        if cnt <= 0:
            try:
                import xml.etree.ElementTree as _ET
                _pr = _ET.parse(pf).getroot()
                _fp = _pr.find("part")
                cnt = len(_fp.findall("measure")) if _fp is not None else 0
            except Exception:
                cnt = 0
        if cnt > 0:
            page_ranges.append((cursor_m, cursor_m + cnt - 1))
            cursor_m += cnt
    res = analyze_musicxml_errors(merged_xml, part_mapping=job.get("part_mapping"), page_ranges=page_ranges or None)
    dismissed_set = {
        (str(x[0]), int(x[1]), int(x[2]))
        for x in (job.get("dismissed_tuplet_measures") or [])
        if isinstance(x, (list, tuple)) and len(x) >= 3
    }
    if dismissed_set and res.get("issues"):
        filtered_issues = []
        for iss in res["issues"]:
            k = (str(iss.get("part_id") or ""), int(iss.get("staff_no") or 1), int(iss.get("measure_index") or 0))
            if k in dismissed_set:
                # Only suppress relaxed false-triplet warnings; never suppress strict mixed-ratio tuplet errors!
                rem_reasons = [r for r in (iss.get("reasons") or []) if "假三连音" not in str(r)]
                if not rem_reasons:
                    continue
                iss = {**iss, "reasons": rem_reasons}
            filtered_issues.append(iss)
        res["issues"] = filtered_issues
        res["total"] = len(filtered_issues)
    return JSONResponse({"ok": True, **res})


@app.post("/api/jobs/{job_id}/fix_clefs")
def fix_job_unexpected_clefs(job_id: str) -> JSONResponse:
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在")
    if job["status"] != "done" or not job.get("result"):
        raise HTTPException(status_code=409, detail="任务尚未完成")

    out_dir = JOBS_DIR / job_id / "out"
    merged_xml = out_dir / job["result"]["merged_file"]
    prev_xml = out_dir / "merged.prev.musicxml"
    try:
        res = fix_unexpected_clefs(merged_xml, prev_xml, part_mapping=job.get("part_mapping"))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"修正谱号失败: {exc}") from exc
    return JSONResponse({"ok": True, "has_undo": res["fixed_count"] > 0, **res})


def _resolve_tuplet_measure_context(job_id: str, job: dict, payload: dict) -> dict:
    out_dir = JOBS_DIR / job_id / "out"
    merged_xml = out_dir / job["result"]["merged_file"]
    page_files = [out_dir / pf for pf in (job["result"].get("page_files") or []) if (out_dir / pf).exists()]
    png_paths = [Path(p) for p in (job.get("png_paths") or [])]

    m_idx = int(payload.get("measureIndex") or payload.get("measure_index") or 1)
    s_idx = int(payload.get("staffIndex") or payload.get("staff_index") or 1)
    part_id = str(payload.get("partId") or payload.get("part_id") or "")
    staff_no = int(payload.get("staffNo") or payload.get("staff_no") or 1)
    label = str(payload.get("label") or f"声部行 {s_idx}")

    loc = _locate_global_measure(page_files, m_idx)
    if loc is None:
        raise HTTPException(status_code=404, detail=f"第 {m_idx} 小节未能定位到原始单页")
    page_no, page_xml, local_m = loc
    if not (1 <= page_no <= len(png_paths)) or not png_paths[page_no - 1].exists():
        raise HTTPException(status_code=404, detail=f"第 {page_no} 页原图缺失")

    sys_counts = _parse_page_system_breakdown(page_xml)
    sys_idx = 0
    m_in_sys = local_m
    expected_sys_measures = max(1, sum(sys_counts) if sys_counts else local_m)
    page_total_m = max(1, sum(sys_counts) if sys_counts else local_m)
    if sys_counts:
        rem = max(0, local_m - 1)
        for idx, cnt in enumerate(sys_counts):
            if rem < cnt or idx == len(sys_counts) - 1:
                sys_idx = idx
                m_in_sys = min(rem, max(0, cnt - 1)) + 1
                expected_sys_measures = max(1, cnt)
                break
            rem -= cnt

    page_start_global_m = m_idx - local_m + 1
    page_end_global_m = page_start_global_m + page_total_m - 1
    page_part_idx, raw_staff_no = _resolve_page_part_for_mark(job, part_id, staff_no, page_no, s_idx)

    return {
        "out_dir": out_dir,
        "merged_xml": merged_xml,
        "prev_xml": out_dir / "merged.prev.musicxml",
        "page_no": page_no,
        "page_xml": page_xml,
        "page_png": png_paths[page_no - 1],
        "sys_idx": sys_idx,
        "m_in_sys": m_in_sys,
        "expected_sys_measures": expected_sys_measures,
        "page_measure_range": (page_start_global_m, page_end_global_m),
        "page_part_idx": page_part_idx if page_part_idx is not None else max(0, s_idx - 1),
        "raw_staff_no": raw_staff_no or staff_no,
        "part_id": part_id or f"P{s_idx}",
        "staff_no": staff_no,
        "measure_no": m_idx,
        "label": label,
    }


@app.post("/api/jobs/{job_id}/tuplet/inspect")
def inspect_job_tuplet(job_id: str, payload: dict = Body(...)) -> JSONResponse:
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在")
    if job["status"] != "done" or not job.get("result"):
        raise HTTPException(status_code=409, detail="任务尚未完成")

    ctx = _resolve_tuplet_measure_context(job_id, job, payload)
    try:
        info = inspect_measure_for_tuplet(
            merged_xml_path=ctx["merged_xml"],
            page_xml_path=ctx["page_xml"],
            page_png_path=ctx["page_png"],
            out_dir=ctx["out_dir"],
            page_no=ctx["page_no"],
            sys_idx=ctx["sys_idx"],
            page_part_idx=ctx["page_part_idx"],
            staff_no_in_part=ctx["raw_staff_no"],
            m_in_sys=ctx["m_in_sys"],
            expected_sys_measures=ctx["expected_sys_measures"],
            part_id=ctx["part_id"],
            staff_no=ctx["staff_no"],
            global_measure_no=ctx["measure_no"],
            label=ctx["label"],
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"连音切图检测失败: {exc}") from exc

    info["crop_url"] = f"/api/jobs/{job_id}/tuplet_crop/{info['crop_file']}?t={int(time.time() * 1000)}"
    return JSONResponse({"ok": True, **info})


@app.get("/api/jobs/{job_id}/tuplet_crop/{filename}")
def get_tuplet_crop_image(job_id: str, filename: str) -> FileResponse:
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="非法文件名")
    p = JOBS_DIR / job_id / "out" / filename
    if not p.exists():
        raise HTTPException(status_code=404, detail="切片图片不存在")
    return FileResponse(p, media_type="image/png")


@app.post("/api/jobs/{job_id}/tuplet/apply")
def apply_job_tuplet(job_id: str, payload: dict = Body(...)) -> JSONResponse:
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在")
    if job["status"] != "done" or not job.get("result"):
        raise HTTPException(status_code=409, detail="任务尚未完成")

    ctx = _resolve_tuplet_measure_context(job_id, job, payload)
    note_indices = [int(i) for i in (payload.get("note_indices") or [])]
    selected_notes_data = payload.get("selected_notes_data") or None
    xml_replace_indices = [int(i) for i in (payload.get("xml_replace_indices") or [])] or None
    target_beats = float(payload.get("target_beats") or 1.0)
    note_type = str(payload.get("note_type") or "32nd")
    scope = str(payload.get("scope") or "page")
    if scope not in ("measure", "row", "page"):
        scope = "page"

    try:
        res = apply_tuplet_template(
            merged_xml_path=ctx["merged_xml"],
            prev_xml_path=ctx["prev_xml"],
            part_id=ctx["part_id"],
            staff_no=ctx["staff_no"],
            measure_no=ctx["measure_no"],
            note_indices=note_indices,
            target_beats=target_beats,
            note_type=note_type,
            scope=scope,
            page_measure_range=ctx["page_measure_range"],
            selected_notes_data=selected_notes_data,
            xml_replace_indices=xml_replace_indices,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"应用连音标定失败: {exc}") from exc

    # Record protected tuplet measures so subsequent row-wide rescans won't overwrite them
    prot = set(tuple(x) for x in (job.get("protected_tuplet_measures") or []) if isinstance(x, (list, tuple)) and len(x) >= 3)
    for u in (res.get("updated") or []):
        prot.add((str(u.get("part_id") or ctx["part_id"]), int(ctx["staff_no"]), int(u.get("measure_no") or ctx["measure_no"])))
    job["protected_tuplet_measures"] = [list(x) for x in sorted(prot)]
    _save_job_meta(job_id)

    return JSONResponse({"ok": True, "has_undo": True, **res})


@app.post("/api/jobs/{job_id}/tuplet/apply_multi")
def apply_job_tuplet_multi(job_id: str, payload: dict = Body(...)) -> JSONResponse:
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在")
    if job["status"] != "done" or not job.get("result"):
        raise HTTPException(status_code=409, detail="任务尚未完成")

    ctx = _resolve_tuplet_measure_context(job_id, job, payload)
    groups = payload.get("groups") or []
    xml_replace_indices = [int(i) for i in (payload.get("xml_replace_indices") or [])] or None
    try:
        res = apply_multi_tuplet_groups(
            merged_xml_path=ctx["merged_xml"],
            prev_xml_path=ctx["prev_xml"],
            part_id=ctx["part_id"],
            staff_no=ctx["staff_no"],
            measure_no=ctx["measure_no"],
            groups=groups,
            xml_replace_indices=xml_replace_indices,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"多组连音应用失败: {exc}") from exc

    prot = set(tuple(x) for x in (job.get("protected_tuplet_measures") or []) if isinstance(x, (list, tuple)) and len(x) >= 3)
    prot.add((ctx["part_id"], int(ctx["staff_no"]), int(ctx["measure_no"])))
    job["protected_tuplet_measures"] = [list(x) for x in sorted(prot)]
    _save_job_meta(job_id)
    return JSONResponse({"ok": True, "has_undo": True, **res})


def _get_all_page_contexts(job_id: str, job: dict) -> list[dict[str, Any]]:
    out_dir = JOBS_DIR / job_id / "out"
    page_files = [out_dir / pf for pf in (job["result"].get("page_files") or []) if (out_dir / pf).exists()]
    png_paths = [Path(p) for p in (job.get("png_paths") or [])]
    pages_info: list[dict[str, Any]] = []
    cursor_m = 1
    for idx, pf in enumerate(page_files):
        page_no = idx + 1
        sys_counts = _parse_page_system_breakdown(pf)
        cnt = sum(sys_counts or [])
        if cnt <= 0:
            try:
                import xml.etree.ElementTree as _ET

                _pr = _ET.parse(pf).getroot()
                _fp = _pr.find("part")
                cnt = len(_fp.findall("measure")) if _fp is not None else 0
            except Exception:
                cnt = 0
        if cnt <= 0:
            continue
        m_start = cursor_m
        m_end = cursor_m + cnt - 1
        cursor_m += cnt
        if 1 <= page_no <= len(png_paths) and png_paths[page_no - 1].exists():
            pages_info.append(
                {
                    "page_no": page_no,
                    "page_xml": pf,
                    "page_png": png_paths[page_no - 1],
                    "sys_counts": sys_counts,
                    "page_measure_range": (m_start, m_end),
                }
            )
    return pages_info


@app.post("/api/jobs/{job_id}/tuplet/candidates")
def find_job_tuplet_candidates(job_id: str, payload: dict = Body(default={})) -> JSONResponse:
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在")
    if job["status"] != "done" or not job.get("result"):
        raise HTTPException(status_code=409, detail="任务尚未完成")

    out_dir = JOBS_DIR / job_id / "out"
    merged_xml = out_dir / job["result"]["merged_file"]
    all_pages = _get_all_page_contexts(job_id, job)
    if not all_pages:
        raise HTTPException(status_code=404, detail="未找到单页原图或单页 XML")

    has_anchor = bool(payload.get("measureIndex") or payload.get("measure_index"))
    if has_anchor:
        ctx = _resolve_tuplet_measure_context(job_id, job, payload)
        anchor_part_id = str(payload.get("partId") or payload.get("part_id") or "")
        anchor_staff_no = int(payload.get("staffNo") or payload.get("staff_no") or 1)
        anchor_measure_no = int(ctx["measure_no"])
        cur_page_no = int(ctx["page_no"])
    else:
        anchor_part_id = str(payload.get("partId") or payload.get("part_id") or "")
        anchor_staff_no = int(payload.get("staffNo") or payload.get("staff_no") or 1)
        anchor_measure_no = 0
        cur_page_no = int(payload.get("page_no") or all_pages[0]["page_no"])

    actual_notes = int(payload.get("actual_notes") or len(payload.get("note_indices") or []) or 7)
    target_beats = float(payload.get("target_beats") or 1.0)
    scope = str(payload.get("scope") or "all_pages")
    if scope not in ("all_pages", "page", "row"):
        scope = "all_pages"

    target_pages = all_pages if scope == "all_pages" else [p for p in all_pages if p["page_no"] == cur_page_no]
    if not target_pages:
        target_pages = all_pages

    cands: list[dict[str, Any]] = []
    try:
        import xml.etree.ElementTree as _ET

        merged_root = _ET.parse(merged_xml).getroot()
        for p_info in target_pages:
            p_no = p_info["page_no"]

            def _make_resolve_fn(page_num: int):
                def _res_fn(pid: str, s_no: int, s_idx_fallback: int) -> tuple[int, int]:
                    pp, rs = _resolve_page_part_for_mark(job, pid, s_no, page_num, s_idx_fallback)
                    return (pp if pp is not None else max(0, s_idx_fallback - 1)), (rs or s_no)
                return _res_fn

            page_cands = find_tuplet_candidates_in_scope(
                merged_xml_path=merged_xml,
                page_xml_path=p_info["page_xml"],
                page_png_path=p_info["page_png"],
                out_dir=out_dir,
                page_no=p_no,
                sys_counts=p_info["sys_counts"],
                page_measure_range=p_info["page_measure_range"],
                anchor_part_id=anchor_part_id,
                anchor_staff_no=anchor_staff_no,
                anchor_measure_no=anchor_measure_no if p_no == cur_page_no else 0,
                actual_notes=actual_notes,
                target_beats=target_beats,
                scope="row" if scope == "row" else "page",
                resolve_part_fn=_make_resolve_fn(p_no),
                merged_root=merged_root,
            )
            cands.extend(page_cands)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"扫描候选小节失败: {exc}") from exc

    dismissed_set = {
        (str(x[0]), int(x[1]), int(x[2]))
        for x in (job.get("dismissed_tuplet_measures") or [])
        if isinstance(x, (list, tuple)) and len(x) >= 3
    }
    protected_set = {
        (str(x[0]), int(x[1]), int(x[2]))
        for x in (job.get("protected_tuplet_measures") or [])
        if isinstance(x, (list, tuple)) and len(x) >= 3
    }

    ts = int(time.time() * 1000)
    active_cands = []
    history_cands = []
    for c in cands:
        c["crop_url"] = f"/api/jobs/{job_id}/tuplet_crop/{c['crop_file']}?t={ts}"
        k = (str(c.get("part_id") or ""), int(c.get("staff_no") or 1), int(c.get("measure_no") or 0))
        if k in dismissed_set:
            history_cands.append({**c, "history_status": "dismissed"})
        elif k in protected_set:
            history_cands.append({**c, "history_status": "fixed"})
        else:
            active_cands.append(c)

    return JSONResponse({
        "ok": True,
        "candidates": active_cands,
        "total": len(active_cands),
        "history": history_cands,
        "history_total": len(history_cands),
        "page_no": cur_page_no,
        "scope": scope,
    })


@app.post("/api/jobs/{job_id}/tuplet/dismiss_batch")
def dismiss_job_tuplet_batch(job_id: str, payload: dict = Body(...)) -> JSONResponse:
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在")
    targets = payload.get("targets") or []
    dism = set(tuple(x) for x in (job.get("dismissed_tuplet_measures") or []) if isinstance(x, (list, tuple)) and len(x) >= 3)
    added = 0
    for dt in targets:
        pid_d = str(dt.get("part_id") or "")
        sn_d = int(dt.get("staff_no") or 1)
        mn_d = int(dt.get("measure_no") or 0)
        if pid_d and mn_d > 0 and (pid_d, sn_d, mn_d) not in dism:
            dism.add((pid_d, sn_d, mn_d))
            added += 1
    job["dismissed_tuplet_measures"] = [list(x) for x in sorted(dism)]
    _save_job_meta(job_id)
    return JSONResponse({"ok": True, "dismissed_count": added})


@app.post("/api/jobs/{job_id}/tuplet/restore_history")
def restore_job_tuplet_history(job_id: str, payload: dict = Body(...)) -> JSONResponse:
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在")
    pid = str(payload.get("part_id") or "")
    s_no = int(payload.get("staff_no") or 1)
    m_no = int(payload.get("measure_no") or 0)
    target = (pid, s_no, m_no)
    job["protected_tuplet_measures"] = [
        x for x in (job.get("protected_tuplet_measures") or [])
        if not (isinstance(x, (list, tuple)) and len(x) >= 3 and (str(x[0]), int(x[1]), int(x[2])) == target)
    ]
    job["dismissed_tuplet_measures"] = [
        x for x in (job.get("dismissed_tuplet_measures") or [])
        if not (isinstance(x, (list, tuple)) and len(x) >= 3 and (str(x[0]), int(x[1]), int(x[2])) == target)
    ]
    _save_job_meta(job_id)
    return JSONResponse({"ok": True})


@app.post("/api/jobs/{job_id}/tuplet/batch_apply")
def batch_apply_job_tuplet(job_id: str, payload: dict = Body(...)) -> JSONResponse:
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在")
    if job["status"] != "done" or not job.get("result"):
        raise HTTPException(status_code=409, detail="任务尚未完成")

    out_dir = JOBS_DIR / job_id / "out"
    merged_xml = out_dir / job["result"]["merged_file"]
    prev_xml = out_dir / "merged.prev.musicxml"
    all_pages = _get_all_page_contexts(job_id, job)
    if not all_pages:
        raise HTTPException(status_code=404, detail="未找到单页原图或单页 XML")

    has_anchor = bool(payload.get("measureIndex") or payload.get("measure_index"))
    if has_anchor:
        ctx = _resolve_tuplet_measure_context(job_id, job, payload)
        sys_counts = _parse_page_system_breakdown(ctx["page_xml"])
    else:
        p0 = all_pages[0]
        ctx = {
            "out_dir": out_dir,
            "merged_xml": merged_xml,
            "prev_xml": prev_xml,
            "page_no": p0["page_no"],
            "page_xml": p0["page_xml"],
            "page_png": p0["page_png"],
            "page_measure_range": p0["page_measure_range"],
            "part_id": str(payload.get("partId") or ""),
            "staff_no": int(payload.get("staffNo") or 1),
            "measure_no": 0,
        }
        sys_counts = p0["sys_counts"]

    note_indices = [int(i) for i in (payload.get("note_indices") or [])]
    selected_notes_data = payload.get("selected_notes_data") or None
    xml_replace_indices = [int(i) for i in (payload.get("xml_replace_indices") or [])] or None
    checked_targets = payload.get("checked_targets") or []
    dismissed_targets = payload.get("dismissed_targets") or []
    target_beats = float(payload.get("target_beats") or 1.0)
    note_type = str(payload.get("note_type") or "auto")
    tuplet_expr = str(payload.get("tuplet_expr") or "").strip()

    def _make_resolve_fn(page_num: int):
        def _res_fn(pid: str, s_no: int, s_idx_fallback: int) -> tuple[int, int]:
            pp, rs = _resolve_page_part_for_mark(job, pid, s_no, page_num, s_idx_fallback)
            return (pp if pp is not None else max(0, s_idx_fallback - 1)), (rs or s_no)
        return _res_fn

    def _page_ctx_for_measure(g_m: int):
        for p_info in all_pages:
            ms, me = p_info["page_measure_range"]
            if ms <= g_m <= me:
                p_no = p_info["page_no"]
                return (
                    p_no,
                    p_info["page_xml"],
                    p_info["page_png"],
                    p_info["sys_counts"],
                    p_info["page_measure_range"],
                    _make_resolve_fn(p_no),
                )
        p0 = all_pages[0]
        return (
            p0["page_no"],
            p0["page_xml"],
            p0["page_png"],
            p0["sys_counts"],
            p0["page_measure_range"],
            _make_resolve_fn(p0["page_no"]),
        )

    try:
        res = batch_apply_tuplet_candidates(
            merged_xml_path=ctx["merged_xml"],
            prev_xml_path=ctx["prev_xml"],
            page_xml_path=ctx["page_xml"],
            page_png_path=ctx["page_png"],
            out_dir=ctx["out_dir"],
            page_no=ctx["page_no"],
            sys_counts=sys_counts,
            page_measure_range=ctx["page_measure_range"],
            anchor_part_id=ctx["part_id"],
            anchor_staff_no=ctx["staff_no"],
            anchor_measure_no=ctx["measure_no"],
            anchor_note_indices=note_indices,
            anchor_selected_notes_data=selected_notes_data,
            anchor_xml_replace_indices=xml_replace_indices,
            checked_targets=checked_targets,
            target_beats=target_beats,
            note_type=note_type,
            resolve_part_fn=_make_resolve_fn(ctx["page_no"]),
            tuplet_expr=tuplet_expr,
            page_context_fn=_page_ctx_for_measure,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"批量应用连音标定失败: {exc}") from exc

    # Record protected tuplet measures from batch apply
    prot = set(tuple(x) for x in (job.get("protected_tuplet_measures") or []) if isinstance(x, (list, tuple)) and len(x) >= 3)
    for t in checked_targets:
        pid_t = str(t.get("part_id") or "")
        sn_t = int(t.get("staff_no") or 1)
        mn_t = int(t.get("measure_no") or 0)
        if any(u.get("part_id") == pid_t and int(u.get("measure_no") or 0) == mn_t for u in (res.get("updated") or [])):
            prot.add((pid_t, sn_t, mn_t))
    job["protected_tuplet_measures"] = [list(x) for x in sorted(prot)]
    # Record unchecked (dismissed) candidates so they won't reappear in future tuplet scans or relaxed alerts
    dism = set(tuple(x) for x in (job.get("dismissed_tuplet_measures") or []) if isinstance(x, (list, tuple)) and len(x) >= 3)
    for dt in dismissed_targets:
        pid_d = str(dt.get("part_id") or "")
        sn_d = int(dt.get("staff_no") or 1)
        mn_d = int(dt.get("measure_no") or 0)
        if pid_d and mn_d > 0:
            dism.add((pid_d, sn_d, mn_d))
    job["dismissed_tuplet_measures"] = [list(x) for x in sorted(dism)]
    _save_job_meta(job_id)

    return JSONResponse({"ok": True, "has_undo": True, **res})


# [DEV-ONLY] 测试用覆盖纠错：一键从 merged.raw.musicxml 重置 merged.musicxml（保留配器映射与自动谱号修正）
@app.post("/api/jobs/{job_id}/dev_reset_merged")
def dev_reset_job_merged(job_id: str) -> JSONResponse:
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在")
    if job["status"] != "done" or not job.get("result"):
        raise HTTPException(status_code=409, detail="任务尚未完成")

    out_dir = JOBS_DIR / job_id / "out"
    merged_xml = out_dir / job["result"]["merged_file"]
    raw_xml = out_dir / "merged.raw.musicxml"
    prev_xml = out_dir / "merged.prev.musicxml"
    if not raw_xml.exists():
        raise HTTPException(status_code=404, detail="未找到初始底稿 merged.raw.musicxml")

    pm = job.get("part_mapping")
    if pm:
        apply_part_mapping(raw_xml, merged_xml, pm)
        fix_unexpected_clefs(merged_xml, None, part_mapping=pm)
    else:
        shutil.copy2(raw_xml, merged_xml)
    prev_xml.unlink(missing_ok=True)
    job["protected_tuplet_measures"] = []
    job["dismissed_tuplet_measures"] = []
    _save_job_meta(job_id)
    return JSONResponse({"ok": True, "has_undo": False, "reapplied_mapping": bool(pm)})


# ============ 可选外部 API（实验用，默认关闭，失败不影响主流程）============

@app.get("/api/llm/presets")
def get_llm_presets() -> JSONResponse:
    return JSONResponse({"presets": LLM_PRESETS})


@app.get("/api/llm/config")
def get_llm_config() -> JSONResponse:
    return JSONResponse({"config": load_llm_config(mask_key=True)})


@app.post("/api/llm/config")
def post_llm_config(payload: dict = Body(...)) -> JSONResponse:
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="配置格式错误")
    cfg = save_llm_config(payload)
    return JSONResponse({"ok": True, "config": load_llm_config(mask_key=True)})


@app.post("/api/llm/models")
async def fetch_llm_remote_models(payload: dict | None = Body(default=None)) -> JSONResponse:
    """Query the provider's OpenAI-compatible GET /models endpoint to refresh live model IDs."""
    import urllib.error
    import urllib.request
    from app.llm_config import resolved_base_url

    body = payload if isinstance(payload, dict) else {}
    saved_cfg = load_llm_config(mask_key=False)
    base_url = str(body.get("base_url") or "").strip().rstrip("/")
    if not base_url:
        preset_key = str(body.get("preset") or saved_cfg.get("preset") or "")
        base_url = str((LLM_PRESETS.get(preset_key) or {}).get("base_url") or resolved_base_url(saved_cfg)).rstrip("/")
    if not base_url:
        return JSONResponse({"ok": False, "error": "请先选择厂商或填写 Base URL"}, status_code=400)

    api_key = str(body.get("api_key") or "").strip()
    if not api_key or set(api_key) == {"*"}:
        api_key = str(saved_cfg.get("api_key") or "").strip()
    if not api_key:
        return JSONResponse({"ok": False, "error": "请先填写或保存 API Key 再同步云端模型"}, status_code=400)

    extra_raw = str(body.get("extra_headers") if "extra_headers" in body else (saved_cfg.get("extra_headers") or ""))
    headers = {"Accept": "application/json", "Authorization": f"Bearer {api_key}"}
    if "anthropic.com" in base_url.lower():
        headers["x-api-key"] = api_key
        headers["anthropic-version"] = "2023-06-01"
    for line in extra_raw.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            if k.strip():
                headers[k.strip()] = v.strip()

    url = f"{base_url}/models"

    def _fetch() -> list[str]:
        req = urllib.request.Request(url, method="GET", headers=headers)
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw = resp.read().decode("utf-8", "replace")
        obj = json.loads(raw)
        items = obj.get("data") if isinstance(obj, dict) else (obj if isinstance(obj, list) else [])
        skip_kws = ("embedding", "embed-", "whisper", "tts", "dall-e", "moderation", "rerank", "babbage", "davinci", "audio-preview", "realtime")
        ids: list[str] = []
        seen: set[str] = set()
        for it in (items or []):
            mid = str((it.get("id") if isinstance(it, dict) else it) or "").strip()
            if not mid or mid in seen:
                continue
            low = mid.lower()
            if any(sk in low for sk in skip_kws):
                continue
            seen.add(mid)
            ids.append(mid)
        ids.sort()
        return ids

    try:
        models = await asyncio.to_thread(_fetch)
        return JSONResponse({"ok": True, "models": models, "count": len(models)})
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", "replace")[:260]
        return JSONResponse({"ok": False, "error": f"拉取失败（HTTP {exc.code}）：{err_body}"}, status_code=400)
    except Exception as exc:
        return JSONResponse({"ok": False, "error": f"拉取云端模型失败：{exc}"}, status_code=400)


@app.post("/api/llm/test")
async def test_llm_connection(payload: dict | None = Body(default=None)) -> JSONResponse:
    started = time.time()
    mode = str((payload or {}).get("mode") or "text").strip().lower()
    try:
        if mode == "vision":
            probe_png = make_vision_probe_png()
            result = await asyncio.to_thread(
                llm_vision,
                probe_png,
                "图中画了什么颜色的几何图形？用简短中文回答（不超过15字）。",
                "image/png",
                system_prompt="",
                temperature=None,
                max_tokens=128,
                json_mode=False,
                history=[],
                max_history_turns=0,
                require_enabled=False,
            )
        else:
            result = await asyncio.to_thread(
                llm_chat,
                [{"role": "user", "content": "回复 OK 两个字母即可。"}],
                None,
                64,
                False,
            )
        return JSONResponse({
            "ok": True,
            "mode": mode,
            "reply": result["text"][:500],
            "finish_reason": result.get("finish_reason", ""),
            "model": result.get("model", ""),
            "usage": result.get("usage", {}),
            "elapsed_sec": round(time.time() - started, 2),
        })
    except LLMError as exc:
        return JSONResponse({"ok": False, "mode": mode, "error": str(exc), "elapsed_sec": round(time.time() - started, 2)})
    except Exception as exc:
        return JSONResponse({"ok": False, "mode": mode, "error": f"未预期错误: {exc}", "elapsed_sec": round(time.time() - started, 2)})


@app.post("/api/llm/vision")
async def llm_vision_experiment(
    files: list[UploadFile] | None = File(None),
    file: UploadFile | None = File(None),
    job_id: str = Form(""),
    page_no: int = Form(0),
    page_nos: str = Form(""),
    text_only: bool = Form(False),
    prompt: str = Form(""),
    system_prompt: str | None = Form(None),
    json_mode: bool = Form(False),
    temperature: str | None = Form(None),
    max_tokens: int | None = Form(None),
    image_detail: str | None = Form(None),
    max_history_turns: int | None = Form(None),
    history: str = Form(""),
) -> JSONResponse:
    """实验接口：支持 0 张（纯文字追问）、1 张或多张图片 + system 提示词 + 滑动窗口多轮历史。"""
    started = time.time()
    try:
        conv: list[dict[str, str]] = []
        if history.strip():
            try:
                raw = json.loads(history)
                if not isinstance(raw, list):
                    raise ValueError("history must be list")
                for h in raw:
                    if isinstance(h, dict) and h.get("role") in ("user", "assistant"):
                        conv.append({"role": h["role"], "content": str(h.get("content") or "")})
            except (ValueError, TypeError):
                raise HTTPException(status_code=400, detail="对话历史格式错误，应为 JSON 数组")

        if not prompt.strip():
            raise HTTPException(status_code=400, detail="请填写提示词")

        images_payload: list[tuple[bytes, str]] = []
        image_sources: list[str] = []

        if not text_only:
            upload_list: list[UploadFile] = []
            if files:
                upload_list.extend([f for f in files if f is not None and f.filename])
            if file is not None and file.filename:
                upload_list.append(file)

            if upload_list:
                for uf in upload_list:
                    data_b = await uf.read()
                    if not data_b:
                        continue
                    images_payload.append((data_b, uf.content_type or "image/png"))
                    image_sources.append(f"upload:{uf.filename}")
            elif job_id.strip():
                job = _JOBS.get(job_id.strip())
                if not job:
                    raise HTTPException(status_code=404, detail="任务不存在")
                pngs = job.get("png_paths") or []
                if not pngs:
                    raise HTTPException(status_code=404, detail="该任务尚未生成页面图像")
                selected_pages: list[int] = []
                if page_nos.strip():
                    try:
                        selected_pages = parse_page_range(page_nos.strip(), len(pngs))
                    except Exception:
                        raise HTTPException(status_code=400, detail="页码范围格式错误，示例：1 或 1,2 或 1-3")
                elif page_no > 0:
                    if page_no > len(pngs):
                        raise HTTPException(status_code=404, detail=f"页码超出范围（共 {len(pngs)} 页）")
                    selected_pages = [page_no]
                for pno in selected_pages[:8]:
                    p = Path(pngs[pno - 1])
                    if not p.exists():
                        raise HTTPException(status_code=404, detail=f"第 {pno} 页图像不存在")
                    images_payload.append((p.read_bytes(), "image/png"))
                    image_sources.append(f"job:{job_id.strip()}:p{pno}")

            if not images_payload:
                raise HTTPException(status_code=400, detail="请上传图片、选择任务页码，或勾选「纯文字追问（不附新图）」")

        result = await asyncio.to_thread(
            llm_vision,
            None,
            prompt,
            "image/png",
            images=images_payload,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            image_detail=image_detail,
            json_mode=json_mode,
            history=conv,
            max_history_turns=max_history_turns,
            require_enabled=True,
        )
        return JSONResponse({
            "ok": True,
            "text": result["text"],
            "reasoning": result.get("reasoning", ""),
            "finish_reason": result.get("finish_reason", ""),
            "truncated": bool(result.get("truncated", False)),
            "model": result.get("model", ""),
            "usage": result.get("usage", {}),
            "elapsed_sec": round(time.time() - started, 2),
            "image_source": ", ".join(image_sources) if image_sources else "text-only",
            "image_sources": image_sources,
            "images_sent": result.get("images_sent", 0),
            "images_compressed": result.get("images_compressed", 0),
            "image_bytes": result.get("sent_bytes", 0),
            "history_turns": result.get("history_turns", 0),
            "history_dropped": result.get("history_dropped", 0),
        })
    except HTTPException:
        raise
    except LLMError as exc:
        return JSONResponse({"ok": False, "error": str(exc), "elapsed_sec": round(time.time() - started, 2)})
    except Exception as exc:
        return JSONResponse({"ok": False, "error": f"未预期错误: {exc}", "elapsed_sec": round(time.time() - started, 2)})


_ROSTER_JOBS: dict[str, dict] = {}
_ROSTER_JOBS_LOCK = threading.Lock()


def _roster_out_root() -> Path:
    from app.paths import get_roster_out_root

    return get_roster_out_root()


@app.post("/api/llm/roster/run")
async def start_roster_test(
    file: UploadFile | None = File(default=None),
    pages: str = Form(""),
    camscanner_file_id: str = Form(""),
    local_only: str = Form(""),
    band_extension: str = Form(""),
    contemporary_extension: str = Form(""),
) -> JSONResponse:
    """上传乐谱（PDF 或图片，或直接沿用第 1 步扫描全能王智能高清结果），后台运行第 2 步全曲乐器总表分析（支持纯本地 0 费用模式、Band 扩展模式与现代技法扩展模式）。"""
    import re
    import pymupdf
    from app.camscanner_mcp import get_enhanced_file
    from app.score_roster import run_step2_roster

    use_local_only = str(local_only or "").strip().lower() in ("1", "true", "yes", "on", "local")
    use_band_ext = str(band_extension or "").strip().lower() in ("1", "true", "yes", "on", "band")
    use_contemp_ext = str(contemporary_extension or "").strip().lower() in ("1", "true", "yes", "on", "contemporary")
    if not use_local_only:
        from app.llm_config import is_llm_configured

        cfg = load_llm_config(mask_key=False)
        if not is_llm_configured(cfg):
            return JSONResponse({"ok": False, "error": "请先在「1. 导入与配置」勾选启用并填写外部 API Key，或改用纯本地模式"}, status_code=400)

    raw_bytes = b""
    orig_name = "score.pdf"
    eff_pages = pages.strip()
    cs_fid = str(camscanner_file_id or "").strip()
    if cs_fid:
        rec = get_enhanced_file(cs_fid)
        if not rec:
            return JSONResponse({"ok": False, "error": "扫描全能王智能高清缓存文件已失效，请重新处理或重新上传"}, status_code=400)
        raw_bytes = Path(rec["path"]).read_bytes()
        orig_name = str(rec.get("filename") or "score_hd.pdf")
        # Already sliced to the requested page range in Step 1 -> scan all pages of the HD sub-PDF (no double-slicing!)
        if rec.get("pre_sliced") and eff_pages == str(rec.get("source_pages_spec") or "").strip():
            eff_pages = ""
    elif file is not None:
        raw_bytes = await file.read()
        orig_name = file.filename or "score.pdf"
    if not raw_bytes:
        return JSONResponse({"ok": False, "error": "请先上传乐谱或完成智能高清处理"}, status_code=400)
    from app.paths import safe_stem_cap

    stem = safe_stem_cap(
        re.sub(r"[^a-zA-Z0-9_\-\u4e00-\u9fff]+", "_", Path(orig_name).stem).strip("_") or "score",
        max_len=36,
    )
    run_id = uuid.uuid4().hex[:10]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = _roster_out_root() / f"{stem}_{stamp}_{run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    ext = Path(orig_name).suffix.lower()
    pdf_path = out_dir / f"{stem}.pdf"
    if ext == ".pdf":
        pdf_path.write_bytes(raw_bytes)
    else:
        # Wrap single uploaded image into a 1-page PDF so the exact same pipeline runs seamlessly
        img_tmp = out_dir / f"input{ext or '.png'}"
        img_tmp.write_bytes(raw_bytes)
        with pymupdf.open() as doc:
            img_doc = pymupdf.open(str(img_tmp))
            pdf_bytes = img_doc.convert_to_pdf()
            img_doc.close()
            pdf_path.write_bytes(pdf_bytes)

    job_state = {
        "run_id": run_id,
        "status": "running",
        "progress": "已接收乐谱，正在初始化...",
        "done_pages": 0,
        "total_pages": 0,
        "out_dir": str(out_dir),
        "filename": orig_name,
        "pages_spec": eff_pages,
        "started_at": time.time(),
        "error": "",
        "metrics": {},
        "markdown": "",
        "conflicts": [],
        "conflict_count": 0,
        "issue_groups": [],
        "issue_group_count": 0,
        "total_issue_count": 0,
        "all_pages": [],
        "active_music_pages": [],
        "excluded_pages": [],
        "correction_history": [],
        "undo_count": 0,
        "last_undo_label": "",
    }
    with _ROSTER_JOBS_LOCK:
        _ROSTER_JOBS[run_id] = job_state

    def _worker() -> None:
        from app.score_roster import extract_conflict_summary

        def _cb(msg: str, done: int, total: int) -> None:
            with _ROSTER_JOBS_LOCK:
                st = _ROSTER_JOBS.get(run_id)
                if st:
                    st["progress"] = msg
                    st["done_pages"] = done
                    st["total_pages"] = total

        try:
            roster = run_step2_roster(
                pdf_path=pdf_path,
                out_dir=out_dir,
                pages_spec=eff_pages,
                local_only=use_local_only,
                enable_band_extension=use_band_ext,
                enable_contemporary_extension=use_contemp_ext,
                mode="sequential",
                include_left_strip=True,
                dpi=200,
                progress_cb=_cb,
            )
            md_path = out_dir / "step2_roster_report.md"
            md_text = md_path.read_text(encoding="utf-8") if md_path.exists() else ""
            csum = extract_conflict_summary(roster)
            with _ROSTER_JOBS_LOCK:
                st = _ROSTER_JOBS.get(run_id)
                if st:
                    st["status"] = "done"
                    st["progress"] = "分析完成"
                    st["metrics"] = roster.get("metrics") or {}
                    st["markdown"] = md_text
                    st["revision"] = csum.get("revision", 1)
                    st["conflicts"] = csum["conflicts"]
                    st["conflict_count"] = csum["conflict_count"]
                    st["issue_groups"] = csum["issue_groups"]
                    st["issue_group_count"] = csum["issue_group_count"]
                    st["total_issue_count"] = csum["total_issue_count"]
                    st["all_pages"] = csum["all_pages"]
                    st["active_music_pages"] = csum.get("active_music_pages", [])
                    st["excluded_pages"] = csum.get("excluded_pages", [])
                    st["correction_history"] = roster.get("correction_history") or []
                    st["undo_count"] = 0
                    st["last_undo_label"] = ""
        except Exception as exc:
            with _ROSTER_JOBS_LOCK:
                st = _ROSTER_JOBS.get(run_id)
                if st:
                    st["status"] = "error"
                    st["error"] = str(exc)
                    st["progress"] = f"执行失败: {exc}"

    threading.Thread(target=_worker, daemon=True).start()
    return JSONResponse({"ok": True, "run_id": run_id, "out_dir": str(out_dir)})


def _resolve_roster_job(run_id: str) -> dict | None:
    """Look up roster run in memory, or seamlessly reload from disk if backend restarted."""
    with _ROSTER_JOBS_LOCK:
        st = _ROSTER_JOBS.get(run_id)
        if st:
            return st
    rid = str(run_id or "").strip()
    if not rid or not rid.isalnum():
        return None
    root = _roster_out_root()
    if not root.exists():
        return None
    matched_dir: Path | None = None
    for d in root.iterdir():
        if d.is_dir() and d.name.endswith(f"_{rid}") and (d / "step2_roster.json").is_file():
            matched_dir = d
            break
    if matched_dir is None:
        return None
    try:
        from app.score_roster import extract_conflict_summary, get_undo_status
        roster = json.loads((matched_dir / "step2_roster.json").read_text(encoding="utf-8"))
        md_p = matched_dir / "step2_roster_report.md"
        md_text = md_p.read_text(encoding="utf-8") if md_p.is_file() else ""
        csum = extract_conflict_summary(roster)
        undo_stat = get_undo_status(matched_dir)
        reloaded = {
            "run_id": rid,
            "status": "done",
            "progress": "已从本地缓存恢复",
            "done_pages": len(roster.get("pages") or []),
            "total_pages": len(roster.get("pages") or []),
            "out_dir": str(matched_dir),
            "filename": Path(str(roster.get("pdf_path") or "score.pdf")).name,
            "pages_spec": str(roster.get("pages_spec") or ""),
            "started_at": matched_dir.stat().st_mtime,
            "error": "",
            "metrics": roster.get("metrics") or {},
            "markdown": md_text,
            "revision": csum.get("revision", 1),
            "ai_triage_pass": int(csum.get("ai_triage_pass") or 0),
            "conflicts": csum["conflicts"],
            "conflict_count": csum["conflict_count"],
            "issue_groups": csum["issue_groups"],
            "issue_group_count": csum["issue_group_count"],
            "total_issue_count": csum["total_issue_count"],
            "all_pages": csum["all_pages"],
            "active_music_pages": csum.get("active_music_pages", []),
            "excluded_pages": csum.get("excluded_pages", []),
            "correction_history": roster.get("correction_history") or [],
            "undo_count": undo_stat["undo_count"],
            "last_undo_label": undo_stat["last_undo_label"],
        }
        with _ROSTER_JOBS_LOCK:
            _ROSTER_JOBS[rid] = reloaded
        return reloaded
    except Exception:
        return None


@app.get("/api/llm/roster-runs")
def list_roster_history_runs(limit: int = 50) -> JSONResponse:
    """列出本地已保存的历史读谱盘点记录（按更新时间倒序），读取不消耗任何 API Token。"""
    from datetime import datetime
    from app.score_roster import get_undo_status

    root = _roster_out_root()
    if not root.exists():
        return JSONResponse({"ok": True, "runs": []})

    entries: list[tuple[float, dict]] = []
    for d in root.iterdir():
        if not d.is_dir():
            continue
        rj_p = d / "step2_roster.json"
        if not rj_p.is_file():
            continue
        parts = d.name.rsplit("_", 1)
        if len(parts) != 2 or not parts[1].isalnum():
            continue
        rid = parts[1]
        try:
            mtime = rj_p.stat().st_mtime
            roster = json.loads(rj_p.read_text(encoding="utf-8"))
            meta = roster.get("metadata") or {}
            metrics = roster.get("metrics") or {}
            pages = roster.get("pages") or []
            active_cnt = sum(1 for p in pages if not p.get("excluded"))
            excl_cnt = sum(1 for p in pages if p.get("excluded"))
            conflict_cnt = sum(1 for p in pages if p.get("needs_human_check") and not p.get("excluded"))
            pdf_name = Path(str(roster.get("pdf_path") or d.name)).name
            title = str(meta.get("title") or Path(pdf_name).stem).strip()
            undo_stat = get_undo_status(d)
            entries.append((mtime, {
                "run_id": rid,
                "folder_name": d.name,
                "out_dir": str(d),
                "title": title,
                "filename": pdf_name,
                "pages_spec": str(roster.get("pages_spec") or ""),
                "total_pages": len(pages),
                "active_pages": active_cnt,
                "excluded_pages": excl_cnt,
                "track_count": len(roster.get("tracks") or []),
                "conflict_count": conflict_cnt,
                "revision": int(roster.get("revision") or 1),
                "undo_count": int(undo_stat.get("undo_count") or 0),
                "vision_model": str(metrics.get("vision_model") or ""),
                "api_calls": int(metrics.get("api_calls") or 0),
                "total_tokens": int((metrics.get("usage") or {}).get("total_tokens") or 0),
                "updated_at": datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M"),
            }))
        except Exception:
            continue

    entries.sort(key=lambda x: x[0], reverse=True)
    runs = [item for _, item in entries[:max(1, min(200, int(limit)))]]
    return JSONResponse({"ok": True, "runs": runs})


def _render_localized_roster_md(out_dir: str | Path | None, fallback_md: str, lang: str) -> str:
    """Render Step 2 roster Markdown in `lang` directly from step2_roster.json when needed."""
    eff = normalize_lang(lang)
    if eff == "zh-CN" and fallback_md:
        return fallback_md
    if not out_dir:
        return fallback_md
    jp = Path(out_dir) / "step2_roster.json"
    if not jp.is_file():
        return fallback_md
    try:
        from app.score_roster import generate_markdown_report

        roster = json.loads(jp.read_text(encoding="utf-8"))
        return generate_markdown_report(roster, lang=eff)
    except Exception:
        return fallback_md


@app.get("/api/llm/roster/{run_id}")
def get_roster_test_status(request: Request, run_id: str, fresh: bool = False, lang: str = "") -> JSONResponse:
    if fresh:
        with _ROSTER_JOBS_LOCK:
            cur = _ROSTER_JOBS.get(run_id)
            if cur and cur.get("status") == "done":
                _ROSTER_JOBS.pop(run_id, None)
    st = _resolve_roster_job(run_id)
    if not st:
        raise HTTPException(status_code=404, detail="测试任务不存在")
    with _ROSTER_JOBS_LOCK:
        snap = dict(st)
    eff_lang = _req_lang(request, lang or None)
    if snap.get("status") == "done":
        snap["markdown"] = _render_localized_roster_md(snap.get("out_dir"), str(snap.get("markdown") or ""), eff_lang)
    snap["elapsed_sec"] = round(time.time() - float(snap.get("started_at", time.time())), 1)
    return JSONResponse({"ok": True, **snap})


@app.get("/api/llm/roster/{run_id}/page/{page_no}/image")
def get_roster_page_image(request: Request, run_id: str, page_no: int, kind: str = "numbered", lang: str = "", ordinal: int = 0) -> FileResponse:
    from app.score_roster import ensure_numbered_page_fresh

    st = _resolve_roster_job(run_id)
    if not st:
        raise HTTPException(status_code=404, detail="测试任务不存在")
    out_dir = Path(st["out_dir"])
    eff_lang = _req_lang(request, lang or None)
    if kind == "strip":
        fp = out_dir / "pages_numbered" / f"page_{page_no:03d}_left_strip.png"
        media = "image/png"
    elif kind == "raw":
        raw_dir = out_dir / "pages_raw"
        fp_png = raw_dir / f"page_{page_no:03d}.png"
        fp_jpg = raw_dir / f"page_{page_no:03d}.jpg"
        if fp_png.exists():
            fp, media = fp_png, "image/png"
        elif fp_jpg.exists():
            fp, media = fp_jpg, "image/jpeg"
        else:
            fp, media = fp_png, "image/png"
            # Subset page-range runs (e.g. pages 4-8) store page_004.png..page_008.png;
            # resolve by 1-based ordinal when exact page_no file is absent.
            if raw_dir.is_dir():
                raw_files = sorted(
                    [p for p in raw_dir.iterdir() if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")],
                    key=lambda p: p.name,
                )
                idx = (ordinal if ordinal > 0 else page_no) - 1
                if 0 <= idx < len(raw_files):
                    fp = raw_files[idx]
                    suf = fp.suffix.lower()
                    media = "image/png" if suf == ".png" else ("image/webp" if suf == ".webp" else "image/jpeg")
    else:
        fp = out_dir / "pages_numbered" / f"page_{page_no:03d}_numbered.jpg"
        media = "image/jpeg"
        roster_json_path = out_dir / "step2_roster.json"
        if roster_json_path.is_file():
            lock = _get_roster_run_lock(run_id)
            with lock:
                try:
                    roster = json.loads(roster_json_path.read_text(encoding="utf-8"))
                    fresh_p = ensure_numbered_page_fresh(roster, out_dir, page_no, lang=eff_lang)
                    if fresh_p is not None and fresh_p.exists():
                        fp = fresh_p
                except Exception:
                    pass
    if not fp.exists():
        raise HTTPException(status_code=404, detail=f"第 {page_no} 页编号图不存在")
    return FileResponse(path=str(fp), media_type=media, headers={"Cache-Control": "no-store"})


_ROSTER_RUN_LOCKS: dict[str, threading.Lock] = {}


def _get_roster_run_lock(run_id: str) -> threading.Lock:
    with _ROSTER_JOBS_LOCK:
        lk = _ROSTER_RUN_LOCKS.get(run_id)
        if lk is None:
            lk = threading.Lock()
            _ROSTER_RUN_LOCKS[run_id] = lk
        return lk


@app.get("/api/llm/roster/{run_id}/crop")
def get_roster_conflict_crop(
    run_id: str,
    page_no: int,
    staff_ids: str = "",
    position: str = "",
    mode: str = "staff_band",
    ref_staff_id: int = 0,
):
    """按具体冲突位置从原分辨率乐谱精确裁切高亮大图（含红框问题行、蓝框实音参考行与行号标记）。"""
    from fastapi.responses import Response
    from app.score_roster import render_conflict_crop_png

    st = _resolve_roster_job(run_id)
    if not st:
        raise HTTPException(status_code=404, detail="测试任务不存在")
    out_dir = Path(st["out_dir"])
    roster_json_path = out_dir / "step2_roster.json"
    if not roster_json_path.exists():
        raise HTTPException(status_code=404, detail="找不到 step2_roster.json")

    sids = [int(x.strip()) for x in staff_ids.split(",") if x.strip().isdigit()]
    try:
        roster = json.loads(roster_json_path.read_text(encoding="utf-8"))
        png_bytes = render_conflict_crop_png(
            roster, out_dir, page_no,
            staff_ids=sids, position_hint=position, mode=mode,
            ref_staff_id=(int(ref_staff_id) if int(ref_staff_id) > 0 else None),
        )
        return Response(content=png_bytes, media_type="image/png")
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"裁图失败: {exc}") from exc


@app.post("/api/llm/roster/{run_id}/correct")
async def correct_roster_conflicts(request: Request, run_id: str, payload: dict = Body(...)) -> JSONResponse:
    """用户对照局部高清截图核实问题后，执行本地快捷修正（0 API 调用）或自然语言调用外部 API 修正。
    内置按 run_id 串行锁、版本号校验与撤回快照保存 (#A1, #B2, #B3)。"""
    from app.score_roster import (
        apply_local_quick_action,
        apply_user_conflict_correction,
        get_undo_status,
        push_undo_snapshot,
    )

    st = _resolve_roster_job(run_id)
    if not st:
        raise HTTPException(status_code=404, detail="测试任务不存在")
    if st.get("status") != "done":
        return JSONResponse({"ok": False, "error": "请等待首次扫描完成后再修正冲突"}, status_code=409)

    local_action = payload.get("local_action")
    if not isinstance(local_action, dict):
        local_action = None

    msg = str(payload.get("message") or "").strip()
    if not local_action and not msg:
        return JSONResponse({"ok": False, "error": "请填写核实说明"}, status_code=400)

    raw_targets = payload.get("target_pages")
    target_pages: list[int] | None = None
    if isinstance(raw_targets, list) and raw_targets:
        target_pages = [int(x) for x in raw_targets if str(x).isdigit()]

    issue_context = payload.get("issue_context")
    if not isinstance(issue_context, dict):
        issue_context = None
    rescan_downstream = bool(payload.get("rescan_downstream", False))
    expected_rev = payload.get("expected_revision")

    out_dir = Path(st["out_dir"])
    roster_json_path = out_dir / "step2_roster.json"
    if not roster_json_path.exists():
        return JSONResponse({"ok": False, "error": "找不到 step2_roster.json"}, status_code=404)

    run_lock = _get_roster_run_lock(run_id)
    started = time.time()

    def _run_serialized() -> dict:
        with run_lock:
            raw_before = roster_json_path.read_text(encoding="utf-8")
            roster = json.loads(raw_before)
            cur_rev = int(roster.get("revision") or 1)
            if expected_rev is not None:
                try:
                    if int(expected_rev) != cur_rev:
                        raise RuntimeError(f"CONFLICT_REV:{cur_rev}")
                except (TypeError, ValueError):
                    pass
            pre_snapshot = json.loads(raw_before)
            if local_action:
                out = apply_local_quick_action(
                    roster,
                    out_dir,
                    local_action,
                    issue_context or {},
                    user_label=msg,
                    rescan_downstream=rescan_downstream,
                )
            else:
                out = apply_user_conflict_correction(
                    roster,
                    out_dir,
                    msg,
                    target_pages=target_pages,
                    issue_context=issue_context,
                    rescan_downstream=rescan_downstream,
                )
            did_mutate = (
                not (local_action and local_action.get("type") == "skip")
                and (
                    bool(out.get("patched_pages"))
                    or bool(out.get("rescanned_pages"))
                    or int(out.get("revision") or cur_rev) != cur_rev
                )
            )
            if did_mutate:
                p_list = out.get("patched_pages") or []
                p_prefix = (",".join(f"P{p}" for p in p_list[:4]) + ("等" if len(p_list) > 4 else "") + " · ") if p_list else ""
                snap_label = f"{p_prefix}{msg or (local_action.get('type') if local_action else '修改')}"
                undo_stat = push_undo_snapshot(out_dir, pre_snapshot, label=snap_label)
            else:
                undo_stat = get_undo_status(out_dir)
            out["undo_count"] = undo_stat["undo_count"]
            out["last_undo_label"] = undo_stat["last_undo_label"]
            return out

    try:
        res = await asyncio.to_thread(_run_serialized)
        with _ROSTER_JOBS_LOCK:
            cur = _ROSTER_JOBS.get(run_id)
            if cur:
                cur["revision"] = res.get("revision", cur.get("revision", 1))
                cur["ai_triage_pass"] = int(res.get("ai_triage_pass", cur.get("ai_triage_pass", 0)) or 0)
                cur["markdown"] = res["markdown"]
                cur["metrics"] = res["metrics"]
                cur["conflicts"] = res["conflicts"]
                cur["conflict_count"] = res["conflict_count"]
                cur["issue_groups"] = res["issue_groups"]
                cur["issue_group_count"] = res["issue_group_count"]
                cur["total_issue_count"] = res["total_issue_count"]
                cur["all_pages"] = res["all_pages"]
                cur["active_music_pages"] = res.get("active_music_pages", [])
                cur["excluded_pages"] = res.get("excluded_pages", [])
                cur["correction_history"] = res["correction_history"]
                cur["undo_count"] = res.get("undo_count", 0)
                cur["last_undo_label"] = res.get("last_undo_label", "")
        out_res = dict(res)
        out_res["markdown"] = _render_localized_roster_md(out_dir, str(res.get("markdown") or ""), _req_lang(request))
        return JSONResponse({
            "ok": True,
            "elapsed_sec": round(time.time() - started, 2),
            **out_res,
        })
    except RuntimeError as exc:
        if str(exc).startswith("CONFLICT_REV:"):
            return JSONResponse(
                {"ok": False, "error": "数据已被另一条修改更新，已刷新最新卡片，请重新确认提交。", "code": "revision_conflict"},
                status_code=409,
            )
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)
    except LLMError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
    except ValueError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
    except Exception as exc:
        return JSONResponse({"ok": False, "error": f"修正失败: {exc}"}, status_code=500)


@app.get("/api/llm/roster/{run_id}/local_mapper_data")
async def get_roster_local_mapper_data(run_id: str) -> JSONResponse:
    """获取纯本地模式逐页每行乐器归属与本地引擎诊断数据（0 API 调用）。"""
    from app.step2_offline_mapper import build_offline_mapper_payload

    st = _resolve_roster_job(run_id)
    if not st:
        raise HTTPException(status_code=404, detail="测试任务不存在")
    out_dir = Path(st["out_dir"])
    roster_json_path = out_dir / "step2_roster.json"
    if not roster_json_path.is_file():
        return JSONResponse({"ok": False, "error": "找不到 step2_roster.json"}, status_code=404)
    try:
        roster = json.loads(roster_json_path.read_text(encoding="utf-8"))
        data = build_offline_mapper_payload(roster)
        return JSONResponse({"ok": True, **data})
    except Exception as exc:
        return JSONResponse({"ok": False, "error": f"读取离线配器数据失败: {exc}"}, status_code=500)


@app.post("/api/llm/roster/{run_id}/local_auto_stitch")
async def auto_stitch_roster_local(run_id: str, payload: dict = Body(default={})) -> JSONResponse:
    """纯本地跨页乐器归属智能拼接（按模板页纵坐标 y0 归一化 + 左侧 OCR 锚点单调动态规划，0 API 调用）。"""
    from app.step2_offline_mapper import compute_local_cross_page_stitch

    st = _resolve_roster_job(run_id)
    if not st:
        raise HTTPException(status_code=404, detail="测试任务不存在")
    out_dir = Path(st["out_dir"])
    roster_json_path = out_dir / "step2_roster.json"
    if not roster_json_path.is_file():
        return JSONResponse({"ok": False, "error": "找不到 step2_roster.json"}, status_code=404)
    try:
        roster = json.loads(roster_json_path.read_text(encoding="utf-8"))
        tpl_page = int(payload.get("template_page_no") or 0)
        tpl_staves = payload.get("template_staves")
        if not isinstance(tpl_staves, list):
            tpl_staves = None
        mode = str(payload.get("mode") or "ynorm_smart").strip()
        scope = str(payload.get("scope") or "all").strip()
        res = compute_local_cross_page_stitch(
            roster,
            template_page_no=tpl_page,
            template_staves=tpl_staves,
            mode=mode,
            scope=scope,
        )
        return JSONResponse(res)
    except ValueError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
    except Exception as exc:
        return JSONResponse({"ok": False, "error": f"本地跨页拼接失败: {exc}"}, status_code=500)


@app.post("/api/llm/roster/{run_id}/local_manual_map")
async def save_roster_local_manual_map(request: Request, run_id: str, payload: dict = Body(default={})) -> JSONResponse:
    """保存纯本地手动逐页每行乐器指派与跨页拼接结果，本地重算全局轨道并刷新编号图（支持撤回，0 API 调用）。"""
    from app.score_roster import get_undo_status, push_undo_snapshot
    from app.step2_offline_mapper import apply_offline_manual_map

    st = _resolve_roster_job(run_id)
    if not st:
        raise HTTPException(status_code=404, detail="测试任务不存在")
    if st.get("status") != "done":
        return JSONResponse({"ok": False, "error": "请等待声部建册完成后再手动保存"}, status_code=409)
    out_dir = Path(st["out_dir"])
    roster_json_path = out_dir / "step2_roster.json"
    if not roster_json_path.is_file():
        return JSONResponse({"ok": False, "error": "找不到 step2_roster.json"}, status_code=404)

    pages_edits = payload.get("pages")
    if not isinstance(pages_edits, list) or not pages_edits:
        return JSONResponse({"ok": False, "error": "没有需要保存的页码修改"}, status_code=400)

    run_lock = _get_roster_run_lock(run_id)
    eff_lang = _req_lang(request)
    started = time.time()

    def _run_serialized() -> dict:
        with run_lock:
            raw_before = roster_json_path.read_text(encoding="utf-8")
            roster = json.loads(raw_before)
            pre_snapshot = json.loads(raw_before)
            out = apply_offline_manual_map(roster, out_dir, pages_edits, lang=eff_lang)
            if out.get("patched_pages"):
                p_list = out["patched_pages"]
                p_prefix = ",".join(f"P{p}" for p in p_list[:4]) + ("等" if len(p_list) > 4 else "")
                undo_stat = push_undo_snapshot(out_dir, pre_snapshot, label=f"{p_prefix} · 离线手动配器")
            else:
                undo_stat = get_undo_status(out_dir)
            out["undo_count"] = undo_stat["undo_count"]
            out["last_undo_label"] = undo_stat["last_undo_label"]
            return out

    try:
        res = await asyncio.to_thread(_run_serialized)
        with _ROSTER_JOBS_LOCK:
            cur = _ROSTER_JOBS.get(run_id)
            if cur:
                cur["revision"] = res.get("revision", cur.get("revision", 1))
                cur["markdown"] = res["markdown"]
                cur["metrics"] = res["metrics"]
                cur["conflicts"] = res["conflicts"]
                cur["conflict_count"] = res["conflict_count"]
                cur["issue_groups"] = res["issue_groups"]
                cur["issue_group_count"] = res["issue_group_count"]
                cur["total_issue_count"] = res["total_issue_count"]
                cur["all_pages"] = res["all_pages"]
                cur["active_music_pages"] = res.get("active_music_pages", [])
                cur["excluded_pages"] = res.get("excluded_pages", [])
                cur["correction_history"] = res["correction_history"]
                cur["undo_count"] = res.get("undo_count", 0)
                cur["last_undo_label"] = res.get("last_undo_label", "")
        out_res = dict(res)
        out_res["markdown"] = _render_localized_roster_md(out_dir, str(res.get("markdown") or ""), eff_lang)
        return JSONResponse({"ok": True, "elapsed_sec": round(time.time() - started, 2), **out_res})
    except Exception as exc:
        return JSONResponse({"ok": False, "error": f"保存离线手动配器失败: {exc}"}, status_code=500)


@app.post("/api/llm/roster/{run_id}/undo")
async def undo_roster_conflict_correction(request: Request, run_id: str, payload: dict = Body(default={})) -> JSONResponse:
    """撤回上一次核实修正（支持连续多步撤回），自动恢复对应页的编号图、JSON 与 MD 报告。"""
    from app.score_roster import undo_last_roster_action

    st = _resolve_roster_job(run_id)
    if not st:
        raise HTTPException(status_code=404, detail="测试任务不存在")
    if st.get("status") != "done":
        return JSONResponse({"ok": False, "error": "请等待首次扫描完成后再撤回"}, status_code=409)

    expected_rev = payload.get("expected_revision") if isinstance(payload, dict) else None
    out_dir = Path(st["out_dir"])
    roster_json_path = out_dir / "step2_roster.json"
    if not roster_json_path.exists():
        return JSONResponse({"ok": False, "error": "找不到 step2_roster.json"}, status_code=404)

    run_lock = _get_roster_run_lock(run_id)
    started = time.time()

    def _run_undo() -> dict:
        with run_lock:
            roster = json.loads(roster_json_path.read_text(encoding="utf-8"))
            cur_rev = int(roster.get("revision") or 1)
            if expected_rev is not None:
                try:
                    if int(expected_rev) != cur_rev:
                        raise RuntimeError(f"CONFLICT_REV:{cur_rev}")
                except (TypeError, ValueError):
                    pass
            return undo_last_roster_action(roster, out_dir)

    try:
        res = await asyncio.to_thread(_run_undo)
        with _ROSTER_JOBS_LOCK:
            cur = _ROSTER_JOBS.get(run_id)
            if cur:
                cur["revision"] = res.get("revision", cur.get("revision", 1))
                cur["ai_triage_pass"] = int(res.get("ai_triage_pass", cur.get("ai_triage_pass", 0)) or 0)
                cur["markdown"] = res["markdown"]
                cur["metrics"] = res["metrics"]
                cur["conflicts"] = res["conflicts"]
                cur["conflict_count"] = res["conflict_count"]
                cur["issue_groups"] = res["issue_groups"]
                cur["issue_group_count"] = res["issue_group_count"]
                cur["total_issue_count"] = res["total_issue_count"]
                cur["all_pages"] = res["all_pages"]
                cur["active_music_pages"] = res.get("active_music_pages", [])
                cur["excluded_pages"] = res.get("excluded_pages", [])
                cur["correction_history"] = res["correction_history"]
                cur["undo_count"] = res.get("undo_count", 0)
                cur["last_undo_label"] = res.get("last_undo_label", "")
        out_res = dict(res)
        out_res["markdown"] = _render_localized_roster_md(out_dir, str(res.get("markdown") or ""), _req_lang(request))
        return JSONResponse({
            "ok": True,
            "elapsed_sec": round(time.time() - started, 2),
            **out_res,
        })
    except RuntimeError as exc:
        if str(exc).startswith("CONFLICT_REV:"):
            return JSONResponse(
                {"ok": False, "error": "数据已被其他操作更新，已刷新最新状态，请重试。", "code": "revision_conflict"},
                status_code=409,
            )
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)
    except ValueError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
    except Exception as exc:
        return JSONResponse({"ok": False, "error": f"撤回失败: {exc}"}, status_code=500)


@app.post("/api/llm/roster/{run_id}/skip_review")
async def skip_roster_review_endpoint(request: Request, run_id: str, payload: dict = Body(default={})) -> JSONResponse:
    """持久化跳过第 2 步单张待核实卡片或一键跳过全部核查（0 API 费用，自动存撤回快照，且清理缺坐标幽灵行以防卡住第 3 步）。"""
    from app.score_roster import skip_roster_review_issues

    st = _resolve_roster_job(run_id)
    if not st:
        raise HTTPException(status_code=404, detail="测试任务不存在")
    if st.get("status") != "done":
        return JSONResponse({"ok": False, "error": "请等待首次扫描完成后再跳过"}, status_code=409)

    body = payload if isinstance(payload, dict) else {}
    skip_all = bool(body.get("skip_all", True))
    instances = body.get("instances") if isinstance(body.get("instances"), list) else None
    page_no = body.get("page_no")
    staff_ids = body.get("staff_ids") if isinstance(body.get("staff_ids"), list) else None
    label_hint = str(body.get("label_hint") or "").strip()

    out_dir = Path(st["out_dir"])
    roster_json_path = out_dir / "step2_roster.json"
    if not roster_json_path.exists():
        return JSONResponse({"ok": False, "error": "找不到 step2_roster.json"}, status_code=404)

    run_lock = _get_roster_run_lock(run_id)
    started = time.time()

    def _run_skip() -> dict:
        with run_lock:
            roster = json.loads(roster_json_path.read_text(encoding="utf-8"))
            return skip_roster_review_issues(
                roster,
                out_dir,
                skip_all=skip_all,
                instances=instances,
                page_no=int(page_no) if page_no is not None else None,
                staff_ids=[int(x) for x in staff_ids if str(x).isdigit()] if staff_ids else None,
                label_hint=label_hint,
            )

    try:
        res = await asyncio.to_thread(_run_skip)
        with _ROSTER_JOBS_LOCK:
            cur = _ROSTER_JOBS.get(run_id)
            if cur:
                cur["revision"] = res.get("revision", cur.get("revision", 1))
                cur["ai_triage_pass"] = int(res.get("ai_triage_pass", cur.get("ai_triage_pass", 0)) or 0)
                cur["markdown"] = res["markdown"]
                cur["metrics"] = res["metrics"]
                cur["conflicts"] = res["conflicts"]
                cur["conflict_count"] = res["conflict_count"]
                cur["issue_groups"] = res["issue_groups"]
                cur["issue_group_count"] = res["issue_group_count"]
                cur["total_issue_count"] = res["total_issue_count"]
                cur["all_pages"] = res["all_pages"]
                cur["active_music_pages"] = res.get("active_music_pages", [])
                cur["excluded_pages"] = res.get("excluded_pages", [])
                cur["correction_history"] = res["correction_history"]
                cur["undo_count"] = res.get("undo_count", 0)
                cur["last_undo_label"] = res.get("last_undo_label", "")
        out_res = dict(res)
        out_res["markdown"] = _render_localized_roster_md(out_dir, str(res.get("markdown") or ""), _req_lang(request))
        return JSONResponse({"ok": True, "elapsed_sec": round(time.time() - started, 2), **out_res})
    except ValueError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
    except Exception as exc:
        return JSONResponse({"ok": False, "error": f"跳过核查失败: {exc}"}, status_code=500)


_STEP2_TRIAGE_JOBS: dict[str, dict] = {}
_STEP2_TRIAGE_LOCK = threading.Lock()


def _prune_old_step2_triage_jobs(now_ts: float) -> None:
    stale = [
        jid for jid, info in _STEP2_TRIAGE_JOBS.items()
        if info.get("status") != "running" and (now_ts - float(info.get("updated_at") or now_ts)) > 3600.0
    ]
    for jid in stale:
        _STEP2_TRIAGE_JOBS.pop(jid, None)


def _sync_roster_job_cache(run_id: str, res: dict) -> None:
    with _ROSTER_JOBS_LOCK:
        cur = _ROSTER_JOBS.get(run_id)
        if cur:
            cur["revision"] = res.get("revision", cur.get("revision", 1))
            cur["ai_triage_pass"] = int(res.get("ai_triage_pass", cur.get("ai_triage_pass", 0)) or 0)
            cur["markdown"] = res["markdown"]
            cur["metrics"] = res["metrics"]
            cur["conflicts"] = res["conflicts"]
            cur["conflict_count"] = res["conflict_count"]
            cur["issue_groups"] = res["issue_groups"]
            cur["issue_group_count"] = res["issue_group_count"]
            cur["total_issue_count"] = res["total_issue_count"]
            cur["all_pages"] = res["all_pages"]
            cur["active_music_pages"] = res.get("active_music_pages", [])
            cur["excluded_pages"] = res.get("excluded_pages", [])
            cur["correction_history"] = res["correction_history"]
            cur["undo_count"] = res.get("undo_count", 0)
            cur["last_undo_label"] = res.get("last_undo_label", "")


@app.post("/api/llm/roster/{run_id}/ai_triage_start")
async def start_ai_triage_roster_step2(run_id: str, payload: dict = Body(default={})) -> JSONResponse:
    """异步启动第 2 步声部名册核实问题 AI 代判后台任务（流程与第 3 步完全一致：支持两轮精修与实时进度轮询）。"""
    from app.score_roster import triage_step2_issues_with_llm
    from app.llm_config import is_llm_configured

    st = _resolve_roster_job(run_id)
    if not st:
        return JSONResponse({"ok": False, "error": "测试任务不存在"}, status_code=404)
    if st.get("status") != "done":
        return JSONResponse({"ok": False, "error": "请等待首次扫描完成后再启动 AI 代判"}, status_code=409)

    cfg = load_llm_config(mask_key=False)
    if not is_llm_configured(cfg):
        return JSONResponse(
            {"ok": False, "error": "当前未启用 AI 通道（本机 Agent 或外部 API）：离线模式可直接点「一键跳过全部核查」或手动快捷按钮（0 费用）"},
            status_code=400,
        )

    out_dir = Path(st["out_dir"])
    body = payload if isinstance(payload, dict) else {}
    force_resolve = body.get("force_resolve", None)
    if force_resolve is not None:
        force_resolve = bool(force_resolve)
    max_workers = max(1, min(6, int(body.get("max_workers") or 4)))
    run_lock = _get_roster_run_lock(run_id)

    now_ts = time.time()
    with _STEP2_TRIAGE_LOCK:
        _prune_old_step2_triage_jobs(now_ts)
        for existing_id, info in _STEP2_TRIAGE_JOBS.items():
            if info.get("run_id") == run_id and info.get("status") == "running":
                return JSONResponse({
                    "ok": True,
                    "job_id": existing_id,
                    "status": "running",
                    "reused": True,
                })
        job_id = f"s2t_{uuid.uuid4().hex[:12]}"
        _STEP2_TRIAGE_JOBS[job_id] = {
            "job_id": job_id,
            "run_id": run_id,
            "status": "running",
            "phase": "running",
            "done": 0,
            "total": 0,
            "current": "正在准备待核问题局部截图...",
            "api_calls": 0,
            "total_tokens": 0,
            "resolved_count": 0,
            "uncertain_count": 0,
            "elapsed_sec": 0.0,
            "started_at": now_ts,
            "updated_at": now_ts,
            "error": None,
            "result": None,
        }

    def _on_progress(prog: dict) -> None:
        with _STEP2_TRIAGE_LOCK:
            rec = _STEP2_TRIAGE_JOBS.get(job_id)
            if not rec:
                return
            rec.update({
                "done": int(prog.get("done") or 0),
                "total": int(prog.get("total") or 0),
                "current": str(prog.get("current") or ""),
                "api_calls": int(prog.get("api_calls") or 0),
                "total_tokens": int(prog.get("total_tokens") or 0),
                "resolved_count": int(prog.get("resolved_count") or 0),
                "uncertain_count": int(prog.get("uncertain_count") or 0),
                "updated_at": time.time(),
            })

    def _worker() -> None:
        try:
            res = triage_step2_issues_with_llm(
                out_dir,
                max_workers=max_workers,
                force_resolve=force_resolve,
                progress_cb=_on_progress,
                run_lock=run_lock,
            )
            _sync_roster_job_cache(run_id, res)
            with _STEP2_TRIAGE_LOCK:
                rec = _STEP2_TRIAGE_JOBS.get(job_id)
                if rec:
                    rec["status"] = "done"
                    rec["phase"] = "done"
                    rec["done"] = int(rec.get("total") or 0)
                    rec["api_calls"] = int(res.get("api_calls") or 0)
                    rec["total_tokens"] = int(res.get("total_tokens") or 0)
                    rec["resolved_count"] = int(res.get("resolved_count") or 0)
                    rec["uncertain_count"] = int(res.get("uncertain_count") or 0)
                    rec["elapsed_sec"] = float(res.get("elapsed_sec") or round(time.time() - rec["started_at"], 2))
                    rec["updated_at"] = time.time()
                    rec["result"] = res
        except Exception as exc:
            with _STEP2_TRIAGE_LOCK:
                rec = _STEP2_TRIAGE_JOBS.get(job_id)
                if rec:
                    rec["status"] = "error"
                    rec["phase"] = "error"
                    err_s = str(exc)
                    if err_s.startswith("CONFLICT_REV:"):
                        err_s = "核实期间数据已被其他操作修改，已放弃覆盖，请刷新后重试。"
                    rec["error"] = err_s
                    rec["elapsed_sec"] = round(time.time() - float(rec.get("started_at") or time.time()), 2)
                    rec["updated_at"] = time.time()

    t = threading.Thread(target=_worker, name=f"step2-triage-{job_id}", daemon=True)
    t.start()
    return JSONResponse({"ok": True, "job_id": job_id, "status": "running"})


@app.get("/api/llm/roster/{run_id}/ai_triage_status/{job_id}")
async def get_ai_triage_roster_step2_status(request: Request, run_id: str, job_id: str) -> JSONResponse:
    """轮询第 2 步声部名册 AI 代判后台任务进度与结果。"""
    with _STEP2_TRIAGE_LOCK:
        rec = _STEP2_TRIAGE_JOBS.get(job_id)
        if not rec or rec.get("run_id") != run_id:
            return JSONResponse({"ok": False, "error": "代判任务不存在或已过期"}, status_code=404)
        status = str(rec.get("status") or "running")
        payload = {
            "ok": True,
            "job_id": job_id,
            "status": status,
            "phase": rec.get("phase", status),
            "done": int(rec.get("done") or 0),
            "total": int(rec.get("total") or 0),
            "current": str(rec.get("current") or ""),
            "api_calls": int(rec.get("api_calls") or 0),
            "total_tokens": int(rec.get("total_tokens") or 0),
            "resolved_count": int(rec.get("resolved_count") or 0),
            "uncertain_count": int(rec.get("uncertain_count") or 0),
            "elapsed_sec": round(
                time.time() - float(rec.get("started_at") or time.time()), 1
            ) if status == "running" else float(rec.get("elapsed_sec") or 0.0),
            "error": rec.get("error"),
        }
        if status == "done":
            raw_res = rec.get("result")
            if isinstance(raw_res, dict) and "markdown" in raw_res:
                st_job = _resolve_roster_job(run_id)
                loc_res = dict(raw_res)
                loc_res["markdown"] = _render_localized_roster_md(
                    st_job.get("out_dir") if st_job else None,
                    str(raw_res.get("markdown") or ""),
                    _req_lang(request),
                )
                payload["result"] = loc_res
            else:
                payload["result"] = raw_res
    return JSONResponse(payload)


@app.post("/api/llm/roster/{run_id}/ai_triage")
async def ai_triage_roster_step2(request: Request, run_id: str, payload: dict = Body(default={})) -> JSONResponse:
    """同步版第 2 步声部名册 AI 代判接口（保留兼容；前端默认走 /ai_triage_start 异步轮询）。"""
    from app.score_roster import triage_step2_issues_with_llm
    from app.llm_config import is_llm_configured

    st = _resolve_roster_job(run_id)
    if not st:
        return JSONResponse({"ok": False, "error": "测试任务不存在"}, status_code=404)
    if st.get("status") != "done":
        return JSONResponse({"ok": False, "error": "请等待首次扫描完成后再启动 AI 代判"}, status_code=409)

    cfg = load_llm_config(mask_key=False)
    if not is_llm_configured(cfg):
        return JSONResponse(
            {"ok": False, "error": "当前未启用 AI 通道（本机 Agent 或外部 API）"},
            status_code=400,
        )

    out_dir = Path(st["out_dir"])
    body = payload if isinstance(payload, dict) else {}
    force_resolve = body.get("force_resolve", None)
    if force_resolve is not None:
        force_resolve = bool(force_resolve)
    max_workers = max(1, min(6, int(body.get("max_workers") or 4)))
    run_lock = _get_roster_run_lock(run_id)

    def _exec() -> dict:
        return triage_step2_issues_with_llm(
            out_dir,
            max_workers=max_workers,
            force_resolve=force_resolve,
            run_lock=run_lock,
        )

    try:
        res = await asyncio.to_thread(_exec)
        _sync_roster_job_cache(run_id, res)
        out_res = dict(res)
        out_res["markdown"] = _render_localized_roster_md(out_dir, str(res.get("markdown") or ""), _req_lang(request))
        return JSONResponse({"ok": True, **out_res})
    except (ValueError, LLMError) as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
    except Exception as exc:
        return JSONResponse({"ok": False, "error": f"AI 代判失败: {exc}"}, status_code=500)


@app.get("/api/llm/roster/{run_id}/markdown")
def get_roster_localized_markdown(request: Request, run_id: str, lang: str = "") -> JSONResponse:
    from app.score_roster import generate_markdown_report

    st = _resolve_roster_job(run_id)
    if not st:
        raise HTTPException(status_code=404, detail="Roster run not found")
    out_dir = Path(st["out_dir"])
    jp = out_dir / "step2_roster.json"
    if not jp.exists():
        raise HTTPException(status_code=404, detail="step2_roster.json not found")
    roster = json.loads(jp.read_text(encoding="utf-8"))
    eff_lang = _req_lang(request, lang or None)
    md = generate_markdown_report(roster, lang=eff_lang)
    return JSONResponse({"ok": True, "lang": eff_lang, "markdown": md})


@app.get("/api/llm/roster/{run_id}/download")
def download_roster_artifact(request: Request, run_id: str, kind: str = "md", lang: str = "") -> FileResponse:
    from app.i18n import export_filename_tags, sanitize_filename_part
    from app.score_roster import generate_markdown_report

    st = _resolve_roster_job(run_id)
    if not st:
        raise HTTPException(status_code=404, detail="测试任务不存在")
    out_dir = Path(st["out_dir"])
    eff_lang = _req_lang(request, lang or None)
    if kind == "json":
        fp = out_dir / "step2_roster.json"
        media = "application/json; charset=utf-8"
        dl_name = f"{Path(st['filename']).stem}_step2_roster.json"
    elif kind == "step3_json":
        fp = out_dir / "step3_page_layout.json"
        media = "application/json; charset=utf-8"
        dl_name = f"{Path(st['filename']).stem}_step3_page_layout.json"
    else:
        jp = out_dir / "step2_roster.json"
        tag = sanitize_filename_part(export_filename_tags(eff_lang)["roster_report"])
        if jp.exists():
            roster = json.loads(jp.read_text(encoding="utf-8"))
            md_txt = generate_markdown_report(roster, lang=eff_lang)
            fp = out_dir / f"step2_roster_report_{eff_lang}.md"
            fp.write_text(md_txt, encoding="utf-8")
        else:
            fp = out_dir / "step2_roster_report.md"
        media = "text/markdown; charset=utf-8"
        dl_name = f"{Path(st['filename']).stem}_{tag}.md"
    if not fp.exists():
        raise HTTPException(status_code=404, detail="结果文件尚未生成")
    return FileResponse(path=str(fp), media_type=media, filename=dl_name)


@app.post("/api/llm/roster/{run_id}/step3/run")
async def run_roster_step3(run_id: str, payload: dict = Body(default={})) -> JSONResponse:
    """运行第 3 步：基于已核实的 step2_roster.json 生成精确非矩形切片（Clean/Ghost/重叠小节窗口）与全局小节网格（0 API 调用）。"""
    from app.score_cropper import run_step3_cropping

    st = _resolve_roster_job(run_id)
    if not st:
        return JSONResponse({"ok": False, "error": "测试任务不存在"}, status_code=404)
    out_dir = Path(st["out_dir"])
    roster_json_path = out_dir / "step2_roster.json"
    if not roster_json_path.exists():
        return JSONResponse({"ok": False, "error": "找不到 step2_roster.json，请先完成第 2 步盘点"}, status_code=404)

    body = payload if isinstance(payload, dict) else {}
    window_bars = max(2, min(6, int(body.get("window_bars") or 3)))
    window_overlap = max(0, min(window_bars - 1, int(body.get("window_overlap") if body.get("window_overlap") is not None else 1)))
    skip_missing_coords = bool(body.get("skip_missing_coords", False))

    run_lock = _get_roster_run_lock(run_id)

    def _exec() -> tuple[dict, dict]:
        from app.score_cropper import load_step3_overrides
        with run_lock:
            roster = json.loads(roster_json_path.read_text(encoding="utf-8"))
            lay = run_step3_cropping(
                roster,
                out_dir,
                window_bars=window_bars,
                window_overlap=window_overlap,
                skip_missing_coords=skip_missing_coords,
            )
            return lay, load_step3_overrides(out_dir)

    try:
        layout, overrides = await asyncio.to_thread(_exec)
        return JSONResponse({"ok": True, "layout": layout, "overrides": overrides})
    except ValueError as exc:
        msg = str(exc)
        if msg.startswith("COORDS_UNKNOWN_BLOCK::"):
            return JSONResponse(
                {"ok": False, "code": "coords_unknown", "error": msg.split("COORDS_UNKNOWN_BLOCK::", 1)[1]},
                status_code=400,
            )
        return JSONResponse({"ok": False, "error": msg}, status_code=400)
    except Exception as exc:
        return JSONResponse({"ok": False, "error": f"第 3 步裁切失败: {exc}"}, status_code=500)


@app.get("/api/llm/roster/{run_id}/step3")
def get_roster_step3(run_id: str) -> JSONResponse:
    from app.score_cropper import _recompute_step3_layout_counts, load_step3_overrides

    st = _resolve_roster_job(run_id)
    if not st:
        return JSONResponse({"ok": False, "error": "测试任务不存在"}, status_code=404)
    out_dir = Path(st["out_dir"])
    p = out_dir / "step3_page_layout.json"
    if not p.is_file():
        return JSONResponse({"ok": True, "exists": False, "layout": None, "overrides": {}})
    try:
        layout = json.loads(p.read_text(encoding="utf-8"))
        _recompute_step3_layout_counts(layout)
        overrides = load_step3_overrides(out_dir)
        return JSONResponse({"ok": True, "exists": True, "layout": layout, "overrides": overrides})
    except Exception as exc:
        return JSONResponse({"ok": False, "error": f"读取第 3 步结果失败: {exc}"}, status_code=500)


@app.post("/api/llm/roster/{run_id}/step3/barline_edit")
async def edit_roster_step3_barlines(run_id: str, payload: dict = Body(default={})) -> JSONResponse:
    """人工增删/拖动单页小节线，保存后自动重算本页及后续全部页的小节号并刷新网格与窗口切片。"""
    from app.score_cropper import apply_step3_barline_override

    st = _resolve_roster_job(run_id)
    if not st:
        return JSONResponse({"ok": False, "error": "测试任务不存在"}, status_code=404)
    out_dir = Path(st["out_dir"])
    body = payload if isinstance(payload, dict) else {}
    try:
        page_no = int(body.get("page_no"))
    except Exception:
        return JSONResponse({"ok": False, "error": "缺少有效的 page_no"}, status_code=400)

    reset = bool(body.get("reset", False))
    systems_xs = body.get("systems") if isinstance(body.get("systems"), dict) else {}
    run_lock = _get_roster_run_lock(run_id)

    def _exec() -> dict:
        with run_lock:
            return apply_step3_barline_override(out_dir, page_no, systems_xs=systems_xs, reset=reset)

    try:
        result = await asyncio.to_thread(_exec)
        return JSONResponse({"ok": True, **result})
    except ValueError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
    except Exception as exc:
        return JSONResponse({"ok": False, "error": f"保存小节线微调失败: {exc}"}, status_code=500)


@app.post("/api/llm/roster/{run_id}/step3/unit_edit")
async def edit_roster_step3_unit(run_id: str, payload: dict = Body(default={})) -> JSONResponse:
    """人工微调单个第 3 步裁切单元（画笔保留/擦除、矩形框选保留/擦除、拖动上下窗口边界），< 0.2s 本地重生成 Clean/Ghost/窗口。"""
    from app.score_cropper import apply_step3_unit_override, load_step3_overrides

    st = _resolve_roster_job(run_id)
    if not st:
        return JSONResponse({"ok": False, "error": "测试任务不存在"}, status_code=404)
    out_dir = Path(st["out_dir"])
    body = payload if isinstance(payload, dict) else {}
    try:
        page_no = int(body.get("page_no"))
        unit_idx = int(body.get("unit_idx"))
    except Exception:
        return JSONResponse({"ok": False, "error": "缺少有效的 page_no 或 unit_idx"}, status_code=400)

    reset = bool(body.get("reset", False))
    c_top = body.get("c_top")
    c_bot = body.get("c_bot")
    ops = body.get("ops") if isinstance(body.get("ops"), list) else []
    run_lock = _get_roster_run_lock(run_id)

    def _exec() -> dict:
        with run_lock:
            res = apply_step3_unit_override(
                out_dir,
                page_no,
                unit_idx,
                c_top=int(round(float(c_top))) if c_top is not None else None,
                c_bot=int(round(float(c_bot))) if c_bot is not None else None,
                ops=ops,
                reset=reset,
            )
            res["overrides"] = load_step3_overrides(out_dir)
            return res

    try:
        result = await asyncio.to_thread(_exec)
        return JSONResponse({"ok": True, **result})
    except ValueError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
    except Exception as exc:
        return JSONResponse({"ok": False, "error": f"保存人工微调失败: {exc}"}, status_code=500)


_STEP3_TRIAGE_JOBS: dict[str, dict] = {}
_STEP3_TRIAGE_LOCK = threading.Lock()


def _prune_old_step3_triage_jobs(now_ts: float) -> None:
    stale = [
        jid for jid, info in _STEP3_TRIAGE_JOBS.items()
        if info.get("status") in ("done", "error") and (now_ts - float(info.get("updated_at") or now_ts)) > 1800.0
    ]
    for jid in stale:
        _STEP3_TRIAGE_JOBS.pop(jid, None)


@app.post("/api/llm/roster/{run_id}/step3/ai_triage_start")
async def start_ai_triage_roster_step3(run_id: str, payload: dict = Body(default={})) -> JSONResponse:
    """异步启动第 3 步 AI 精修后台任务（逐单元落盘断点续传，长谱永不 HTTP 超时），返回 job_id 供前端轮询实时进度。"""
    from app.score_cropper import triage_step3_doubts_with_llm

    st = _resolve_roster_job(run_id)
    if not st:
        return JSONResponse({"ok": False, "error": "测试任务不存在"}, status_code=404)
    from app.llm_config import is_llm_configured

    cfg = load_llm_config(mask_key=False)
    if not is_llm_configured(cfg):
        return JSONResponse(
            {"ok": False, "error": "当前未启用 AI 通道（本机 Agent 或外部 API）：离线模式可直接点「一键跳过全部核查」或手动框选微调（0 费用）"},
            status_code=400,
        )
    out_dir = Path(st["out_dir"])
    body = payload if isinstance(payload, dict) else {}
    batch_size = max(1, min(8, int(body.get("batch_size") or 6)))
    force_resolve = body.get("force_resolve", None)
    if force_resolve is not None:
        force_resolve = bool(force_resolve)
    run_lock = _get_roster_run_lock(run_id)

    now_ts = time.time()
    with _STEP3_TRIAGE_LOCK:
        _prune_old_step3_triage_jobs(now_ts)
        # If this run_id already has an active running triage job, attach to it instead of duplicating
        for existing_id, info in _STEP3_TRIAGE_JOBS.items():
            if info.get("run_id") == run_id and info.get("status") == "running":
                return JSONResponse({
                    "ok": True,
                    "job_id": existing_id,
                    "status": "running",
                    "reused": True,
                })
        job_id = f"s3t_{uuid.uuid4().hex[:12]}"
        _STEP3_TRIAGE_JOBS[job_id] = {
            "job_id": job_id,
            "run_id": run_id,
            "status": "running",
            "phase": "running",
            "done": 0,
            "total": 0,
            "current": "正在扫描待精修单元...",
            "api_calls": 0,
            "total_tokens": 0,
            "resolved_keep": 0,
            "resolved_erase": 0,
            "escalated_critical": 0,
            "elapsed_sec": 0.0,
            "started_at": now_ts,
            "updated_at": now_ts,
            "error": None,
            "result": None,
        }

    def _on_progress(prog: dict) -> None:
        with _STEP3_TRIAGE_LOCK:
            rec = _STEP3_TRIAGE_JOBS.get(job_id)
            if not rec:
                return
            rec.update({
                "phase": prog.get("phase", "running"),
                "done": int(prog.get("done") or 0),
                "total": int(prog.get("total") or 0),
                "current": str(prog.get("current") or ""),
                "api_calls": int(prog.get("api_calls") or 0),
                "total_tokens": int(prog.get("total_tokens") or 0),
                "resolved_keep": int(prog.get("resolved_keep") or 0),
                "resolved_erase": int(prog.get("resolved_erase") or 0),
                "escalated_critical": int(prog.get("escalated_critical") or 0),
                "elapsed_sec": float(prog.get("elapsed_sec") or 0.0),
                "updated_at": time.time(),
            })

    def _worker() -> None:
        try:
            # S2: Pass run_lock into triage so network VLM I/O runs unlocked while disk write-backs stay serialized & guarded!
            res = triage_step3_doubts_with_llm(
                out_dir,
                batch_size=batch_size,
                force_resolve=force_resolve,
                progress_cb=_on_progress,
                run_lock=run_lock,
            )
            with _STEP3_TRIAGE_LOCK:
                rec = _STEP3_TRIAGE_JOBS.get(job_id)
                if rec:
                    rec["status"] = "done"
                    rec["phase"] = "done"
                    rec["elapsed_sec"] = float(res.get("elapsed_sec") or round(time.time() - rec["started_at"], 2))
                    rec["updated_at"] = time.time()
                    rec["result"] = res
        except Exception as exc:
            with _STEP3_TRIAGE_LOCK:
                rec = _STEP3_TRIAGE_JOBS.get(job_id)
                if rec:
                    rec["status"] = "error"
                    rec["phase"] = "error"
                    rec["error"] = str(exc)
                    rec["elapsed_sec"] = round(time.time() - float(rec.get("started_at") or time.time()), 2)
                    rec["updated_at"] = time.time()

    t = threading.Thread(target=_worker, name=f"step3-triage-{job_id}", daemon=True)
    t.start()
    return JSONResponse({"ok": True, "job_id": job_id, "status": "running"})


@app.get("/api/llm/roster/{run_id}/step3/ai_triage_status/{job_id}")
async def get_ai_triage_roster_step3_status(run_id: str, job_id: str) -> JSONResponse:
    """轮询第 3 步 AI 精修后台任务进度与结果。"""
    with _STEP3_TRIAGE_LOCK:
        rec = _STEP3_TRIAGE_JOBS.get(job_id)
        if not rec or rec.get("run_id") != run_id:
            return JSONResponse({"ok": False, "error": "精修任务不存在或已过期"}, status_code=404)
        status = str(rec.get("status") or "running")
        payload = {
            "ok": True,
            "job_id": job_id,
            "status": status,
            "phase": rec.get("phase", status),
            "done": int(rec.get("done") or 0),
            "total": int(rec.get("total") or 0),
            "current": str(rec.get("current") or ""),
            "api_calls": int(rec.get("api_calls") or 0),
            "total_tokens": int(rec.get("total_tokens") or 0),
            "resolved_keep": int(rec.get("resolved_keep") or 0),
            "resolved_erase": int(rec.get("resolved_erase") or 0),
            "escalated_critical": int(rec.get("escalated_critical") or 0),
            "elapsed_sec": round(
                time.time() - float(rec.get("started_at") or time.time()), 1
            ) if status == "running" else float(rec.get("elapsed_sec") or 0.0),
            "error": rec.get("error"),
        }
        if status == "done":
            payload["result"] = rec.get("result")
    return JSONResponse(payload)


@app.post("/api/llm/roster/{run_id}/step3/ai_triage")
async def ai_triage_roster_step3(run_id: str, payload: dict = Body(default={})) -> JSONResponse:
    """同步版第 3 步 AI 批量代判接口（保留兼容；长谱推荐使用 /step3/ai_triage_start 异步接口）。"""
    from app.score_cropper import triage_step3_doubts_with_llm

    st = _resolve_roster_job(run_id)
    if not st:
        return JSONResponse({"ok": False, "error": "测试任务不存在"}, status_code=404)
    from app.llm_config import is_llm_configured

    cfg = load_llm_config(mask_key=False)
    if not is_llm_configured(cfg):
        return JSONResponse(
            {"ok": False, "error": "当前未启用 AI 通道（本机 Agent 或外部 API）：离线模式可直接点「一键跳过全部核查」或手动框选微调（0 费用）"},
            status_code=400,
        )
    out_dir = Path(st["out_dir"])
    body = payload if isinstance(payload, dict) else {}
    batch_size = max(1, min(8, int(body.get("batch_size") or 6)))
    force_resolve = body.get("force_resolve", None)
    if force_resolve is not None:
        force_resolve = bool(force_resolve)
    run_lock = _get_roster_run_lock(run_id)

    def _exec() -> dict:
        return triage_step3_doubts_with_llm(
            out_dir,
            batch_size=batch_size,
            force_resolve=force_resolve,
            run_lock=run_lock,
        )

    try:
        result = await asyncio.to_thread(_exec)
        return JSONResponse({"ok": True, **result})
    except (ValueError, LLMError) as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
    except Exception as exc:
        return JSONResponse({"ok": False, "error": f"AI 批量代判失败: {exc}"}, status_code=500)


@app.post("/api/llm/roster/{run_id}/step3/skip_review")
async def skip_roster_step3_review(run_id: str, payload: dict = Body(default={})) -> JSONResponse:
    """0 费用一键跳过第 3 步全部核查项（或跳过单张存疑卡片/单页疑似小节线），按自动几何规则确定性落位并放行。"""
    from app.score_cropper import skip_step3_review

    st = _resolve_roster_job(run_id)
    if not st:
        return JSONResponse({"ok": False, "error": "测试任务不存在"}, status_code=404)
    out_dir = Path(st["out_dir"])
    body = payload if isinstance(payload, dict) else {}
    skip_all = bool(body.get("skip_all", True))
    skip_barline_suspect = bool(body.get("skip_barline_suspect", False))
    page_no = body.get("page_no")
    unit_idx = body.get("unit_idx")
    run_lock = _get_roster_run_lock(run_id)

    def _exec() -> dict:
        with run_lock:
            return skip_step3_review(
                out_dir,
                skip_all=skip_all,
                page_no=int(page_no) if page_no is not None else None,
                unit_idx=int(unit_idx) if unit_idx is not None else None,
                skip_barline_suspect=skip_barline_suspect,
            )

    try:
        result = await asyncio.to_thread(_exec)
        return JSONResponse({"ok": True, **result})
    except ValueError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
    except Exception as exc:
        return JSONResponse({"ok": False, "error": f"跳过第 3 步核查失败: {exc}"}, status_code=500)


@app.get("/api/llm/roster/{run_id}/step3/image")
def get_roster_step3_image(request: Request, run_id: str, kind: str = "grid", file: str = "", lang: str = "") -> FileResponse:
    st = _resolve_roster_job(run_id)
    if not st:
        raise HTTPException(status_code=404, detail="测试任务不存在")
    safe_name = Path(str(file or "")).name
    if not safe_name:
        raise HTTPException(status_code=400, detail="缺少文件名")
    run_out_dir = Path(st["out_dir"])
    if kind == "raw":
        fp = run_out_dir / "pages_raw" / safe_name
        if not fp.is_file():
            raise HTTPException(status_code=404, detail="原图不存在")
        return FileResponse(path=str(fp), media_type="image/png", headers={"Cache-Control": "no-store"})
    out_dir = run_out_dir / "step3_crops"
    sub_map = {
        "grid": ("pages_grid", "image/jpeg"),
        "clean": ("clean", "image/png"),
        "ghost": ("ghost", "image/png"),
        "window": ("windows", "image/png"),
        "roi": ("roi", "image/png"),
        "mask": ("masks", "image/png"),
        "doubt": ("doubts", "image/png"),
    }
    if kind not in sub_map:
        raise HTTPException(status_code=400, detail="不支持的图片类型")
    sub_dir, media = sub_map[kind]
    fp = out_dir / sub_dir / safe_name
    if not fp.is_file():
        raise HTTPException(status_code=404, detail="切片图不存在")
    eff_lang = _req_lang(request, lang or None)
    if eff_lang != "zh-CN" and kind in ("grid", "ghost"):
        lock = _get_roster_run_lock(run_id)
        with lock:
            try:
                from app.score_cropper import ensure_localized_ghost_image, ensure_localized_grid_image

                loc_p = (
                    ensure_localized_grid_image(run_out_dir, safe_name, eff_lang)
                    if kind == "grid"
                    else ensure_localized_ghost_image(run_out_dir, safe_name, eff_lang)
                )
                if loc_p is not None and loc_p.is_file():
                    fp = loc_p
            except Exception:
                pass
    return FileResponse(path=str(fp), media_type=media, headers={"Cache-Control": "no-store"})


# ==================== Step 4: OMR Reading & MusicXML Export ====================

_STEP4_LOCK = threading.Lock()
_STEP4_JOBS: dict[str, dict[str, Any]] = {}


def _register_step4_preview_job(run_id: str, out_dir: Path, xml_file: str | None = None) -> dict[str, Any] | None:
    """Register/refresh a Step 4 MusicXML file as a standard Tab-4 preview & playback job in _JOBS."""
    import hashlib

    from app.paths import fs_path

    step4_dir = out_dir / "step4_omr"
    step5_dir = out_dir / "step5_omr"
    if not fs_path(step4_dir).is_dir() and not fs_path(step5_dir).is_dir():
        return None
    target: Path | None = None
    if xml_file:
        rel_clean = str(xml_file).strip().replace("\\", "/")
        if rel_clean.startswith("step5/parts/"):
            cand = step5_dir / "parts" / Path(rel_clean).name
        elif rel_clean.startswith("step5/"):
            cand = step5_dir / Path(rel_clean).name
        else:
            cand_s5 = step5_dir / Path(rel_clean).name
            cand_s4 = step4_dir / Path(rel_clean).name
            cand = cand_s5 if fs_path(cand_s5).is_file() else cand_s4
        if fs_path(cand).is_file() and cand.name.endswith((".musicxml", ".xml")):
            target = cand
    if target is None:
        # Prefer Step 5 full score recorded in step5_report.json (handles custom '<stem>_<status>.musicxml' names)
        s5_rep_p = step5_dir / "step5_report.json"
        if fs_path(s5_rep_p).is_file():
            try:
                s5_rep = json.loads(fs_path(s5_rep_p).read_text(encoding="utf-8"))
                fs_file = str((s5_rep.get("full_score") or {}).get("file") or "").strip()
                if fs_file and fs_path(step5_dir / fs_file).is_file():
                    target = step5_dir / fs_file
            except Exception:
                pass
    if target is None:
        for cand in (
            step5_dir / "step5_full_score.musicxml",
            step4_dir / "step4_full_score.musicxml",
            step4_dir / "step4_preview.musicxml",
        ):
            if fs_path(cand).is_file():
                target = cand
                break
    if target is None and fs_path(step5_dir).is_dir():
        s5_xmls = sorted(fs_path(step5_dir).glob("*.musicxml"))
        if s5_xmls:
            target = s5_xmls[0]
    if target is None and fs_path(step4_dir).is_dir():
        xmls = sorted(fs_path(step4_dir).glob("*.musicxml"))
        if xmls:
            target = xmls[0]
    if target is None:
        return None

    job_id = "s4_" + hashlib.md5(f"{run_id}::{target.name}".encode("utf-8")).hexdigest()[:8]
    job_dir = JOBS_DIR / job_id
    job_out = job_dir / "out"
    job_out.mkdir(parents=True, exist_ok=True)
    raw_xml = job_out / "merged.raw.musicxml"
    merged_xml = job_out / "merged.musicxml"
    content = fs_path(target).read_bytes()
    raw_xml.write_bytes(content)
    merged_xml.write_bytes(content)

    parts_info = inspect_musicxml_parts(raw_xml)
    if not parts_info:
        return None

    display_name = f"{out_dir.name}_{target.name}"
    result = {
        "elapsed_sec": 0.0,
        "pages": 0,
        "parts": len(parts_info),
        "measures_per_part": {p["id"]: p["measure_count"] for p in parts_info},
        "global_divisions": 0,
        "slurs_removed": 0,
        "reverted_pos_count": 0,
        "ocr_words_count": 0,
        "text_style_counts": {"tempo": 0, "technique": 0, "expression": 0},
        "extreme_octave_warnings": [],
        "merged_file": "merged.musicxml",
        "page_files": [],
    }
    _JOBS[job_id] = {
        "job_id": job_id,
        "status": "done",
        "done_pages": 0,
        "total_pages": 0,
        "message": f"第 4 步已生成 {display_name}",
        "options": {"source": "step4", "roster_run_id": run_id, "step4_file": target.name},
        "png_paths": [],
        "uploads": [display_name],
        "result": result,
    }
    _save_job_meta(job_id)
    content_sha1 = hashlib.sha1(content).hexdigest()[:12]
    return {"job_id": job_id, "file": target.name, "parts": len(parts_info), "content_sha1": content_sha1}


def _build_step4_disk_summary(out_dir: Path, pages: str | None = None) -> dict[str, Any]:
    """Read current Step 4 artifacts on disk for status polling, live progress, and downloads."""
    step3_p = out_dir / "step3_page_layout.json"
    step4_dir = out_dir / "step4_omr"
    has_step3 = step3_p.is_file()
    total_pages = 0
    if has_step3:
        try:
            s3 = json.loads(step3_p.read_text(encoding="utf-8"))
            total_pages = int(s3.get("total_pages") or len(s3.get("pages") or []))
        except Exception:
            pass

    def _safe_json(p: Path) -> dict[str, Any] | None:
        from app.step4_omr.schema import load_json_if_exists

        d = load_json_if_exists(p)
        return d if isinstance(d, dict) else None

    s4a = _safe_json(step4_dir / "step4a_copista.json")
    s4b = _safe_json(step4_dir / "step4b_vlm_raw.json")
    s4c = _safe_json(step4_dir / "step4c_verified.json")
    metrics = _safe_json(step4_dir / "step4_metrics.json")

    dry_run_plan = None
    if has_step3 and s4a:
        try:
            from app.step4_omr.loader import load_step4_jobs
            from app.step4_omr.pipeline import summarize_dry_run_plan

            _, _, jobs = load_step4_jobs(out_dir, pages=pages or None)
            if jobs:
                dry_run_plan = summarize_dry_run_plan(jobs, s4a)
        except Exception:
            dry_run_plan = (metrics or {}).get("dry_run_plan")
    elif metrics and metrics.get("dry_run_plan"):
        dry_run_plan = metrics["dry_run_plan"]

    xml_files: list[dict[str, Any]] = []
    if step4_dir.is_dir():
        raw_xmls = sorted(step4_dir.glob("*.musicxml"))
        # Put unified full score & main preview first
        def _xml_sort(p: Path) -> tuple[int, str]:
            if p.name == "step4_full_score.musicxml" or "_第4步初稿总谱_" in p.name:
                return (0, p.name)
            if p.name == "step4_preview.musicxml" or "_第4步初稿_" in p.name:
                return (1, p.name)
            if p.name.startswith("step4_preview_") or "_第4步_" in p.name:
                return (2, p.name)
            return (3, p.name)

        for p in sorted(raw_xmls, key=_xml_sort):
            is_pri = (
                p.name in ("step4_full_score.musicxml", "step4_preview.musicxml")
                or "_第4步初稿总谱_" in p.name
                or "_第4步初稿_" in p.name
            )
            xml_files.append({
                "file": p.name,
                "size_kb": round(p.stat().st_size / 1024.0, 1),
                "is_primary": is_pri,
            })

    s5_report = _safe_json(out_dir / "step5_omr" / "step5_report.json")
    return {
        "has_step3": has_step3,
        "total_pages": total_pages,
        "step4a_units": len((s4a or {}).get("units") or []),
        "step4b_units": len((s4b or {}).get("units") or []),
        "step4b_window_calls": len((s4b or {}).get("window_calls") or []),
        "step4c_units": len((s4c or {}).get("units") or []),
        "step4c_ghost_calls": len((s4c or {}).get("ghost_calls") or []),
        "dry_run_plan": dry_run_plan,
        "metrics": metrics,
        "xml_files": xml_files,
        "has_metrics": metrics is not None,
        "step5": s5_report,
    }


@app.get("/api/llm/roster/{run_id}/step4/status")
def get_roster_step4_status(run_id: str, pages: str = "") -> JSONResponse:
    st = _resolve_roster_job(run_id)
    if not st:
        return JSONResponse({"ok": False, "error": "测试任务不存在"}, status_code=404)
    out_dir = Path(st["out_dir"])
    with _STEP4_LOCK:
        job_snap = dict(_STEP4_JOBS[run_id]) if run_id in _STEP4_JOBS else None
    if job_snap and job_snap.get("status") == "running" and job_snap.get("started_ts"):
        job_snap["elapsed_sec"] = round(time.time() - float(job_snap["started_ts"]), 1)
    disk = _build_step4_disk_summary(out_dir, pages=(pages.strip() or (job_snap or {}).get("pages") or None))
    return JSONResponse({"ok": True, "run_id": run_id, "job": job_snap, "disk": disk})


@app.get("/api/step4/agent-prompt")
async def get_step4_agent_prompt(
    request: Request,
    run_id: str = "",
    pages: str = "",
    profile: str = "standard",
    lang: str = "",
) -> JSONResponse:
    """生成适用于任意桌面端 Agent（Antigravity / WorkBuddy / Claude Code / Codex / Cursor / OpenClaw 等）的一键接管口令。"""
    from app.agent_step4_cli import build_agent_handoff_prompt, resolve_run_dir

    prof_low = str(profile or "").strip().lower()
    prof = prof_low if prof_low in ("standard", "precision", "workbuddy") else "standard"
    eff_lang = _req_lang(request, lang or None)
    rd = None
    rid = str(run_id or "").strip()
    if rid:
        try:
            rd = resolve_run_dir(rid)
        except Exception:
            rd = None
    prompt_txt = build_agent_handoff_prompt(rd, pages=str(pages or "").strip(), profile=prof, lang=eff_lang)
    skill_dir = (
        "notelens-workbuddy"
        if prof == "workbuddy"
        else ("omr-step4-precision" if prof == "precision" else "omr-step4-high")
    )
    return JSONResponse({
        "ok": True,
        "profile": prof,
        "lang": eff_lang,
        "run_dir": str(rd) if rd is not None else "",
        "skill_path": str(PROJECT_ROOT / "agent_skill" / skill_dir / "SKILL.md"),
        "prompt": prompt_txt,
    })


@app.post("/api/agent/stage-input")
async def stage_agent_input_file(
    file: UploadFile | None = File(None),
    camscanner_file_id: str = Form(""),
    pages: str = Form(""),
) -> JSONResponse:
    """将首页已选中的乐谱文件（或 CamScanner 高清结果）落盘到本地临时输入目录，返回真实绝对路径供 Agent 口令直接调用。"""
    from datetime import datetime
    import re

    raw_bytes = b""
    orig_name = "score.pdf"
    eff_pages = str(pages or "").strip()
    cs_fid = str(camscanner_file_id or "").strip()
    if cs_fid:
        rec = get_enhanced_file(cs_fid)
        if not rec:
            return JSONResponse({"ok": False, "error": "扫描全能王智能高清缓存文件已失效，请重新上传"}, status_code=400)
        raw_bytes = Path(rec["path"]).read_bytes()
        orig_name = str(rec.get("filename") or "score_hd.pdf")
        if rec.get("pre_sliced") and eff_pages == str(rec.get("source_pages_spec") or "").strip():
            eff_pages = ""
    elif file is not None:
        raw_bytes = await file.read()
        orig_name = file.filename or "score.pdf"

    if not raw_bytes:
        return JSONResponse({"ok": False, "error": "未收到乐谱文件"}, status_code=400)

    ext = Path(orig_name).suffix.lower() or ".pdf"
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", Path(orig_name).stem).strip("._ ") or "score"
    stage_dir = _roster_out_root().parent / "_agent_staged" / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    staged_path = (stage_dir / f"{stem}{ext}").resolve()
    staged_path.write_bytes(raw_bytes)
    return JSONResponse({
        "ok": True,
        "path": str(staged_path),
        "filename": staged_path.name,
        "effective_pages": eff_pages,
    })


_AGENT_SYNC_LOCK = threading.Lock()
_AGENT_SYNC_FILE_MTIME: float = 0.0
_AGENT_SYNC_STATE: dict[str, Any] = {
    "seq": 0,
    "sync_id": "",
    "run_id": "",
    "job_id": "",
    "file": "",
    "title": "",
    "completed_at": 0.0,
}


def _agent_sync_file() -> Path:
    return _roster_out_root().parent / "_agent_latest_sync.json"


def _load_persisted_agent_sync() -> dict[str, Any]:
    global _AGENT_SYNC_FILE_MTIME
    with _AGENT_SYNC_LOCK:
        fp = _agent_sync_file()
        if fp.is_file():
            try:
                st_mtime = fp.stat().st_mtime
                if st_mtime > _AGENT_SYNC_FILE_MTIME or not _AGENT_SYNC_STATE.get("sync_id"):
                    saved = json.loads(fp.read_text(encoding="utf-8"))
                    if isinstance(saved, dict) and saved.get("sync_id") and saved.get("run_id"):
                        saved_ts = float(saved.get("completed_at") or 0.0)
                        cur_ts = float(_AGENT_SYNC_STATE.get("completed_at") or 0.0)
                        if (not _AGENT_SYNC_STATE.get("sync_id")) or (
                            str(saved.get("sync_id")) != str(_AGENT_SYNC_STATE.get("sync_id"))
                            and saved_ts >= cur_ts
                        ):
                            _AGENT_SYNC_STATE.update({
                                "seq": max(int(saved.get("seq") or 1), int(_AGENT_SYNC_STATE.get("seq") or 0) + 1),
                                "sync_id": str(saved.get("sync_id") or ""),
                                "run_id": str(saved.get("run_id") or ""),
                                "job_id": str(saved.get("job_id") or ""),
                                "file": str(saved.get("file") or ""),
                                "title": str(saved.get("title") or ""),
                                "completed_at": saved_ts,
                                "requires_review": bool(saved.get("requires_review")),
                            })
                    _AGENT_SYNC_FILE_MTIME = st_mtime
            except Exception:
                pass
        return dict(_AGENT_SYNC_STATE)


@app.post("/api/agent/notify-complete")
def notify_agent_compile_complete(payload: dict = Body(default={})) -> JSONResponse:
    """由外部 Agent 的 compile CLI 在完成第 5 步合成后自动调用：将 MusicXML 注册进看谱试听并推送到前端页面。"""
    global _AGENT_SYNC_FILE_MTIME
    body = payload if isinstance(payload, dict) else {}
    raw_rid = str(body.get("run_id") or "").strip()
    raw_dir = str(body.get("run_dir") or "").strip()
    step5_file = str(body.get("step5_file") or "").strip()
    req_sync_id = str(body.get("sync_id") or "").strip()

    rid = raw_rid
    out_dir: Path | None = None
    st = _resolve_roster_job(rid) if rid else None
    if st:
        out_dir = Path(st["out_dir"])
        rid = str(st.get("run_id") or rid)
    elif raw_dir:
        cand = Path(raw_dir)
        if cand.is_dir() and (cand / "step2_roster.json").is_file():
            out_dir = cand
            if not rid and "_" in cand.name:
                rid = cand.name.rsplit("_", 1)[-1]
            _resolve_roster_job(rid)

    if out_dir is None or not rid:
        return JSONResponse({"ok": False, "error": "找不到对应的本地转录目录"}, status_code=404)

    xml_hint = f"step5/{Path(step5_file).name}" if step5_file else None
    info = _register_step4_preview_job(rid, out_dir, xml_file=xml_hint)
    if not info:
        info = _register_step4_preview_job(rid, out_dir, xml_file=None)
    if not info:
        return JSONResponse({"ok": False, "error": "未找到可载入的 MusicXML 文件"}, status_code=404)

    title = out_dir.name
    try:
        rj = json.loads((out_dir / "step2_roster.json").read_text(encoding="utf-8"))
        title = str((rj.get("metadata") or {}).get("title") or "").strip() or out_dir.name
    except Exception:
        pass

    with _AGENT_SYNC_LOCK:
        _AGENT_SYNC_STATE["seq"] = int(_AGENT_SYNC_STATE.get("seq") or 0) + 1
        _AGENT_SYNC_STATE["sync_id"] = req_sync_id or uuid.uuid4().hex[:12]
        _AGENT_SYNC_STATE["run_id"] = rid
        _AGENT_SYNC_STATE["job_id"] = str(info.get("job_id") or "")
        _AGENT_SYNC_STATE["file"] = str(info.get("file") or "")
        _AGENT_SYNC_STATE["title"] = title
        _AGENT_SYNC_STATE["requires_review"] = bool(body.get("requires_review"))
        _AGENT_SYNC_STATE["completed_at"] = time.time()
        snap = dict(_AGENT_SYNC_STATE)
        try:
            fp = _agent_sync_file()
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(json.dumps(snap, ensure_ascii=False, indent=2), encoding="utf-8")
            _AGENT_SYNC_FILE_MTIME = fp.stat().st_mtime
        except Exception:
            pass

    return JSONResponse({"ok": True, **snap})


@app.get("/api/agent/latest-sync")
def get_agent_latest_sync() -> JSONResponse:
    """供前端轻量轮询：检测外部 Agent 是否刚完成了新的第 5 步乐谱合成，以便自动载入看谱试听。"""
    snap = _load_persisted_agent_sync()
    return JSONResponse({"ok": True, **snap})


@app.get("/api/agent/full-pipeline-prompt")
async def get_agent_full_pipeline_prompt(
    request: Request,
    filename: str = "",
    pages: str = "",
    band: bool = False,
    contemporary: bool = False,
    profile: str = "standard",
    lang: str = "",
) -> JSONResponse:
    """生成无外部 API Key 时，供桌面端 AI Agent 一键驱动完整 1→5 步全流程的英文通用口令。"""
    from app.agent_step4_cli import build_agent_full_pipeline_prompt

    prof_low = str(profile or "").strip().lower()
    prof = prof_low if prof_low in ("standard", "precision", "workbuddy") else "standard"
    eff_lang = _req_lang(request, lang or None)
    prompt_txt = build_agent_full_pipeline_prompt(
        pdf_hint=str(filename or "").strip(),
        pages=str(pages or "").strip(),
        enable_band=bool(band),
        enable_contemporary=bool(contemporary),
        profile=prof,
        lang=eff_lang,
    )
    return JSONResponse({
        "ok": True,
        "profile": prof,
        "lang": eff_lang,
        "prompt": prompt_txt,
    })


def _launch_step4_bg(
    run_id: str,
    out_dir: Path,
    *,
    mode: str,
    preset: str,
    pages: str | None,
    model_dense: str | None,
    model_simple: str | None,
    force: bool,
    normalize_playback_terms: bool = True,
) -> JSONResponse:
    if not (out_dir / "step3_page_layout.json").is_file():
        return JSONResponse({"ok": False, "error": "请先完成第 3 步精确切片，再运行第 4 步"}, status_code=400)
    if mode == "full" and preset != "local":
        from app.llm_config import is_llm_configured

        cfg = load_llm_config(mask_key=False)
        if not is_llm_configured(cfg):
            return JSONResponse(
                {"ok": False, "error": "当前未配置外部 API Key，请点绿色「纯本地生成（0 费用）」、点「复制桌面端 Agent 口令」交给桌面端 Agent 接管，或在「1. 导入与配置」填好 API Key"},
                status_code=400,
            )

    with _STEP4_LOCK:
        cur = _STEP4_JOBS.get(run_id)
        if cur and cur.get("status") == "running":
            return JSONResponse({"ok": False, "error": "当前任务正在运行第 4 步，请稍候"}, status_code=409)
        _STEP4_JOBS[run_id] = {
            "run_id": run_id,
            "mode": mode,
            "preset": preset,
            "pages": pages or "",
            "status": "running",
            "started_ts": time.time(),
            "elapsed_sec": 0.0,
            "progress": {
                "stage": "init",
                "label": "正在准备...",
                "detail": "",
                "done": 0,
                "total": 0,
                "pct": 1,
            },
            "error": "",
            "metrics": None,
        }

    def _on_step4_progress(info: dict[str, Any]) -> None:
        with _STEP4_LOCK:
            j = _STEP4_JOBS.get(run_id)
            if j and j.get("status") == "running":
                j["progress"] = dict(info)
                j["elapsed_sec"] = round(time.time() - float(j["started_ts"]), 1)

    def _worker() -> None:
        from app.step4_omr.pipeline import run_step4_pipeline

        try:
            res = run_step4_pipeline(
                out_dir,
                pages=pages or None,
                preset=preset,
                model_dense=model_dense or None,
                model_simple=model_simple or None,
                dry_run=(mode == "dry_run"),
                force=force,
                normalize_playback_terms=normalize_playback_terms,
                progress_cb=_on_step4_progress,
            )
            preview_info = None
            if mode == "full":
                try:
                    preview_info = _register_step4_preview_job(run_id, out_dir)
                except Exception:
                    preview_info = None
            with _STEP4_LOCK:
                j = _STEP4_JOBS.get(run_id)
                if j:
                    j["status"] = "done"
                    j["elapsed_sec"] = round(time.time() - float(j["started_ts"]), 1)
                    j["progress"] = {
                        "stage": "done",
                        "label": "调用次数预估完成" if mode == "dry_run" else "已完成",
                        "detail": "",
                        "done": int(res.get("units_selected") or 1),
                        "total": int(res.get("units_selected") or 1),
                        "pct": 100,
                    }
                    j["metrics"] = res
                    if preview_info:
                        j["preview_job_id"] = preview_info["job_id"]
                        j["preview_file"] = preview_info["file"]
        except Exception as exc:
            with _STEP4_LOCK:
                j = _STEP4_JOBS.get(run_id)
                if j:
                    j["status"] = "error"
                    j["elapsed_sec"] = round(time.time() - float(j["started_ts"]), 1)
                    j["error"] = str(exc)

    threading.Thread(target=_worker, daemon=True, name=f"step4-{run_id[:8]}").start()
    return JSONResponse({"ok": True, "run_id": run_id, "status": "running", "mode": mode, "preset": preset})


@app.post("/api/llm/roster/{run_id}/step4/dry_run")
def run_roster_step4_dry_run(run_id: str, payload: dict = Body(default={})) -> JSONResponse:
    st = _resolve_roster_job(run_id)
    if not st:
        return JSONResponse({"ok": False, "error": "测试任务不存在"}, status_code=404)
    body = payload if isinstance(payload, dict) else {}
    preset = str(body.get("preset") or "high").strip().lower()
    if preset == "eco":
        preset = "low"
    if preset not in ("local", "low", "high", "max"):
        preset = "high"
    pages = str(body.get("pages") or "").strip() or None
    return _launch_step4_bg(
        run_id,
        Path(st["out_dir"]),
        mode="dry_run",
        preset=preset,
        pages=pages,
        model_dense=None,
        model_simple=None,
        force=bool(body.get("force", False)),
    )


@app.post("/api/llm/roster/{run_id}/step4/run")
def run_roster_step4_full(run_id: str, payload: dict = Body(default={})) -> JSONResponse:
    st = _resolve_roster_job(run_id)
    if not st:
        return JSONResponse({"ok": False, "error": "测试任务不存在"}, status_code=404)
    body = payload if isinstance(payload, dict) else {}
    preset = str(body.get("preset") or "high").strip().lower()
    if preset == "eco":
        preset = "low"
    if preset not in ("local", "low", "high", "max"):
        preset = "high"
    pages = str(body.get("pages") or "").strip() or None
    model_dense = str(body.get("model_dense") or "").strip() or None
    model_simple = str(body.get("model_simple") or "").strip() or None
    return _launch_step4_bg(
        run_id,
        Path(st["out_dir"]),
        mode="full",
        preset=preset,
        pages=pages,
        model_dense=model_dense,
        model_simple=model_simple,
        force=bool(body.get("force", False)),
        normalize_playback_terms=bool(body.get("normalize_playback_terms", True)),
    )


@app.post("/api/llm/roster/{run_id}/step4/load_preview")
def load_roster_step4_into_preview(run_id: str, payload: dict = Body(default={})) -> JSONResponse:
    """Register a Step 4 MusicXML output into Tab 4 ('实时看谱与试听') and return its job_id."""
    st = _resolve_roster_job(run_id)
    if not st:
        return JSONResponse({"ok": False, "error": "测试任务不存在"}, status_code=404)
    body = payload if isinstance(payload, dict) else {}
    xml_file = str(body.get("file") or "").strip() or None
    try:
        info = _register_step4_preview_job(run_id, Path(st["out_dir"]), xml_file=xml_file)
    except Exception as exc:
        return JSONResponse({"ok": False, "error": f"载入实时看谱失败: {exc}"}, status_code=500)
    if not info:
        return JSONResponse({"ok": False, "error": "未找到可用的第 4 步 MusicXML 文件"}, status_code=404)
    return JSONResponse({"ok": True, **info})


@app.get("/api/llm/roster/{run_id}/step4/download")
def download_roster_step4_file(run_id: str, file: str = "") -> FileResponse:
    from app.paths import fs_path

    st = _resolve_roster_job(run_id)
    if not st:
        raise HTTPException(status_code=404, detail="测试任务不存在")
    safe_name = Path(str(file or "")).name
    if not safe_name or not safe_name.endswith((".musicxml", ".xml", ".json")):
        raise HTTPException(status_code=400, detail="不支持的文件名")
    fp = fs_path(Path(st["out_dir"]) / "step4_omr" / safe_name)
    if not fp.is_file():
        raise HTTPException(status_code=404, detail="第 4 步输出文件不存在")
    media = "application/vnd.recordare.musicxml+xml" if safe_name.endswith((".musicxml", ".xml")) else "application/json"
    return FileResponse(path=str(fp), media_type=media, filename=safe_name, headers={"Cache-Control": "no-store"})


@app.post("/api/llm/roster/{run_id}/step5/synthesize")
def run_roster_step5_synthesize(run_id: str, payload: dict = Body(default={})) -> JSONResponse:
    """Run Step 5 deterministic full-score alignment, de-condensing, cross-page stitching & part export ($0)."""
    st = _resolve_roster_job(run_id)
    if not st:
        return JSONResponse({"ok": False, "error": "测试任务不存在"}, status_code=404)
    out_dir = Path(st["out_dir"])
    if not (out_dir / "step4_omr" / "step4c_verified.json").is_file():
        return JSONResponse({"ok": False, "error": "请先完成第 4 步识谱，再运行第 5 步整曲终合"}, status_code=400)
    body = payload if isinstance(payload, dict) else {}
    try:
        from app.step5_synth import run_step5_synthesis

        rep = run_step5_synthesis(
            out_dir,
            include_silent_tracks=bool(body.get("include_silent_tracks", False)),
            emit_concert_score=bool(body.get("emit_concert_score", True)),
            emit_parts_zip=bool(body.get("emit_parts_zip", True)),
            normalize_playback_terms=bool(body.get("normalize_playback_terms", True)),
        )
        preview_info = None
        try:
            fs_name = str((rep.get("full_score") or {}).get("file") or "step5_full_score.musicxml")
            preview_info = _register_step4_preview_job(run_id, out_dir, xml_file=f"step5/{fs_name}")
        except Exception:
            preview_info = None
        return JSONResponse({
            "ok": True,
            "run_id": run_id,
            "report": rep,
            "preview_job_id": preview_info["job_id"] if preview_info else None,
            "preview_file": preview_info["file"] if preview_info else None,
        })
    except Exception as exc:
        return JSONResponse({"ok": False, "error": f"第 5 步终合失败: {exc}"}, status_code=500)


@app.get("/api/llm/roster/{run_id}/step5/download")
def download_roster_step5_file(run_id: str, file: str = "") -> FileResponse:
    from app.paths import fs_path

    st = _resolve_roster_job(run_id)
    if not st:
        raise HTTPException(status_code=404, detail="测试任务不存在")
    rel = str(file or "").strip().replace("\\", "/")
    step5_dir = Path(st["out_dir"]) / "step5_omr"
    if rel.startswith("parts/"):
        safe_name = Path(rel).name
        fp = fs_path(step5_dir / "parts" / safe_name)
    else:
        safe_name = Path(rel).name
        fp = fs_path(step5_dir / safe_name)
    if not safe_name or not safe_name.endswith((".musicxml", ".xml", ".zip", ".json")):
        raise HTTPException(status_code=400, detail="不支持的文件名")
    if not fp.is_file():
        raise HTTPException(status_code=404, detail="第 5 步输出文件不存在")
    if safe_name.endswith(".zip"):
        media = "application/zip"
    elif safe_name.endswith(".json"):
        media = "application/json"
    else:
        media = "application/vnd.recordare.musicxml+xml"
    return FileResponse(path=str(fp), media_type=media, filename=safe_name, headers={"Cache-Control": "no-store"})


# ==================== Step 1: CamScanner Official MCP + OAuth 2.1 ====================

@app.get("/api/camscanner/status")
def api_camscanner_status() -> JSONResponse:
    from app.camscanner_mcp import get_status

    return JSONResponse({"ok": True, **get_status()})


@app.post("/api/camscanner/oauth/start")
async def api_camscanner_oauth_start(request: Request) -> JSONResponse:
    from app.camscanner_mcp import CamScannerError, start_oauth_login

    origin = str(request.base_url).rstrip("/")
    callback_url = f"{origin}/api/camscanner/oauth/callback"
    try:
        data = await asyncio.to_thread(start_oauth_login, callback_url)
        return JSONResponse({"ok": True, **data})
    except CamScannerError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
    except Exception as exc:
        return JSONResponse({"ok": False, "error": f"启动扫描全能王授权失败: {exc}"}, status_code=500)


@app.get("/api/camscanner/oauth/callback")
async def api_camscanner_oauth_callback(
    code: str = "",
    state: str = "",
    error: str = "",
    error_description: str = "",
) -> HTMLResponse:
    import html as _html
    from app.camscanner_mcp import CamScannerError, finish_oauth_callback

    def _notify_js(payload_json: str, auto_close: bool = False) -> str:
        close_js = "setTimeout(function(){try{window.close();}catch(e){}}, 700);" if auto_close else ""
        return (
            f"<script>(function(){{"
            f"var p={payload_json};"
            f"try{{if(window.opener){{window.opener.postMessage(p,'*');}}}}catch(e){{}}"
            f"try{{if(typeof BroadcastChannel!=='undefined'){{var bc=new BroadcastChannel('notelens_camscanner_oauth');bc.postMessage(p);bc.close();}}}}catch(e){{}}"
            f"try{{localStorage.setItem('nl_cs_oauth_evt',JSON.stringify(Object.assign({{ts:Date.now()}},p)));}}catch(e){{}}"
            f"{close_js}"
            f"}})();</script>"
        )

    if error:
        msg = _html.escape(f"{error}: {error_description or '用户取消了授权'}")
        err_js = json.dumps({"type": "camscanner_oauth_done", "ok": False, "error": error_description or error}, ensure_ascii=False)
        return HTMLResponse(
            f"<!doctype html><meta charset='utf-8'><title>授权未完成</title>"
            f"<body style='font-family:sans-serif;padding:28px;color:#991b1b;text-align:center;'>"
            f"<h3>扫描全能王授权未完成</h3><p>{msg}</p>"
            f"{_notify_js(err_js, auto_close=False)}"
            f"</body>",
            status_code=400,
        )
    if not code or not state:
        return HTMLResponse(
            "<!doctype html><meta charset='utf-8'><body style='font-family:sans-serif;padding:28px;'>缺少 code 或 state 参数。</body>",
            status_code=400,
        )
    try:
        res = await asyncio.to_thread(finish_oauth_callback, code, state)
        payload_js = json.dumps({"type": "camscanner_oauth_done", "ok": True, **res}, ensure_ascii=False)
        tools_n = int(res.get("tools_count") or 0)
        return HTMLResponse(
            f"<!doctype html><meta charset='utf-8'><title>扫描全能王已连接</title>"
            f"<body style='font-family:sans-serif;padding:28px;color:#065f46;text-align:center;'>"
            f"<h2>✓ 扫描全能王官方授权成功</h2>"
            f"<p>已同步 {tools_n} 个官方工具，软件状态已自动更新（若本页未自动关闭，直接切回软件即可）。</p>"
            f"{_notify_js(payload_js, auto_close=True)}</body>"
        )
    except CamScannerError as exc:
        err_s = str(exc)
        payload_js = json.dumps({"type": "camscanner_oauth_done", "ok": False, "error": err_s}, ensure_ascii=False)
        return HTMLResponse(
            f"<!doctype html><meta charset='utf-8'><title>授权失败</title>"
            f"<body style='font-family:sans-serif;padding:28px;color:#991b1b;text-align:center;'>"
            f"<h3>扫描全能王授权失败</h3><p>{_html.escape(err_s)}</p>"
            f"{_notify_js(payload_js, auto_close=False)}"
            f"</body>",
            status_code=400,
        )


@app.post("/api/camscanner/logout")
def api_camscanner_logout() -> JSONResponse:
    from app.camscanner_mcp import logout

    logout()
    return JSONResponse({"ok": True})


@app.get("/api/camscanner/tools")
async def api_camscanner_tools(refresh: bool = False) -> JSONResponse:
    from app.camscanner_mcp import CamScannerError, mcp_list_tools

    try:
        tools = await asyncio.to_thread(mcp_list_tools, force_refresh=refresh)
        return JSONResponse({"ok": True, "tools": tools})
    except CamScannerError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
    except Exception as exc:
        return JSONResponse({"ok": False, "error": f"拉取工具列表失败: {exc}"}, status_code=500)


@app.post("/api/camscanner/enhance")
async def api_camscanner_enhance(
    file: UploadFile = File(...),
    pages: str = Form(""),
) -> JSONResponse:
    from app.camscanner_mcp import CamScannerError, enhance_file_with_camscanner

    raw_bytes = await file.read()
    if not raw_bytes:
        return JSONResponse({"ok": False, "error": "上传的文件为空"}, status_code=400)
    fname = file.filename or "score.pdf"
    try:
        rec = await asyncio.to_thread(enhance_file_with_camscanner, raw_bytes, fname, pages_spec=pages.strip())
        return JSONResponse({
            "ok": True,
            **rec,
            "download_url": f"/api/camscanner/download/{rec['file_id']}",
        })
    except CamScannerError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
    except Exception as exc:
        return JSONResponse({"ok": False, "error": f"扫描全能王智能高清处理失败: {exc}"}, status_code=500)


@app.get("/api/camscanner/download/{file_id}")
def api_camscanner_download(file_id: str) -> FileResponse:
    from app.camscanner_mcp import get_enhanced_file

    rec = get_enhanced_file(file_id)
    if not rec:
        raise HTTPException(status_code=404, detail="智能高清 PDF 不存在或已过期")
    return FileResponse(
        path=rec["path"],
        media_type="application/pdf",
        filename=rec["filename"],
    )


def _req_lang(request: Request | None = None, explicit: str | None = None) -> str:
    if explicit and str(explicit).strip():
        return normalize_lang(explicit)
    if request is not None:
        hdr = request.headers.get("x-ui-lang") or request.query_params.get("lang")
        if hdr:
            return normalize_lang(hdr)
    return get_ui_lang()


@app.get("/api/i18n/languages")
def api_i18n_languages() -> JSONResponse:
    cur = get_ui_lang()
    return JSONResponse({
        "ok": True,
        "current": cur,
        "meta": get_lang_meta(cur),
        "languages": list(SUPPORTED_LANGUAGES),
    })


@app.post("/api/i18n/lang")
def api_i18n_set_lang(payload: dict = Body(default_factory=dict)) -> JSONResponse:
    raw = str((payload or {}).get("lang") or "").strip()
    if not raw:
        return JSONResponse({"ok": False, "error": "Missing lang parameter"}, status_code=400)
    code = set_ui_lang(raw)
    return JSONResponse({
        "ok": True,
        "lang": code,
        "meta": get_lang_meta(code),
    })


@app.get("/api/i18n/bundle/{lang}")
def api_i18n_bundle(lang: str) -> JSONResponse:
    bundle = load_locale_bundle(lang)
    return JSONResponse({"ok": True, **bundle})


# ==================== Step 6: Harmony Analysis (Non-Destructive) ====================

def _step6_public_view(analysis: dict) -> dict:
    """Return compact UI payload without heavy pre-viterbi/pp/raw internal arrays."""
    return {
        k: v for k, v in analysis.items()
        if k not in ("pre_viterbi_events", "pp_events", "raw_events", "_live_synced_files")
    }


def _resolve_step6_xml_from_run(run_id: str, rel_file: str = "") -> tuple[Path, str]:
    from app.paths import fs_path

    st = _resolve_roster_job(run_id)
    if not st:
        raise HTTPException(status_code=404, detail="指定任务不存在")
    out_dir = Path(st["out_dir"])
    rel = str(rel_file or "").strip().replace("\\", "/")
    cands: list[Path] = []
    if rel:
        if rel.startswith("step5/parts/"):
            cands.append(out_dir / "step5_omr" / "parts" / Path(rel).name)
        elif rel.startswith("step5/"):
            cands.append(out_dir / "step5_omr" / Path(rel).name)
        else:
            cands.append(out_dir / "step4_omr" / Path(rel).name)
    cands.extend([
        out_dir / "step5_omr" / "step5_concert_score.musicxml",
        out_dir / "step5_omr" / "step5_full_score.musicxml",
        out_dir / "step4_omr" / "step4_merged.musicxml",
    ])
    # Also scan localized / titled MusicXML score outputs in step5_omr (prefer concert pitch!) and step4_omr
    step5_dir = fs_path(out_dir / "step5_omr")
    if step5_dir.is_dir():
        s5_xmls = sorted(
            [p for p in step5_dir.iterdir() if p.is_file() and p.suffix.lower() in (".musicxml", ".xml", ".mxl")],
            key=lambda p: (
                0 if "实音总谱" in p.name else (1 if "concert" in p.name.lower() else (2 if "总谱" in p.name else 3)),
                -p.stat().st_mtime,
            ),
        )
        cands.extend(s5_xmls)
    step4_dir = fs_path(out_dir / "step4_omr")
    if step4_dir.is_dir():
        s4_xmls = sorted(
            [p for p in step4_dir.iterdir() if p.is_file() and p.suffix.lower() in (".musicxml", ".xml", ".mxl")],
            key=lambda p: (
                0 if ("初稿总谱" in p.name or "merged" in p.name.lower()) else (1 if "总谱" in p.name else 2),
                -p.stat().st_size,
            ),
        )
        cands.extend(s4_xmls)
    for c in cands:
        fp = fs_path(c)
        if fp.is_file():
            return fp, str(st.get("pdf_name") or fp.stem)
    raise HTTPException(status_code=404, detail="当前任务尚未生成可供和声分析的 MusicXML 总谱")


@app.get("/api/step6/harmony/status")
def api_step6_harmony_status() -> JSONResponse:
    from app.step6_harmony.pipeline import resolve_harmony_engine_status

    return JSONResponse({"ok": True, **resolve_harmony_engine_status()})


@app.post("/api/step6/harmony/analyze")
async def api_step6_harmony_analyze(payload: dict = Body(default_factory=dict)) -> JSONResponse:
    from app.step6_harmony.pipeline import analyze_musicxml_harmony, save_analysis

    body = payload if isinstance(payload, dict) else {}
    run_id = str(body.get("run_id") or "").strip()
    rel_file = str(body.get("file") or "").strip()
    example_name = str(body.get("example_name") or "").strip()
    style = str(body.get("style") or "classical").strip().lower()
    granularity = str(body.get("granularity") or "standard").strip().lower()
    key_gran = str(body.get("key_granularity") or "macro").strip().lower()

    if example_name:
        safe_name = Path(example_name).name
        xml_p = PROJECT_ROOT / "docs" / "examples" / safe_name
        if not xml_p.is_file():
            return JSONResponse({"ok": False, "error": f"内置样例不存在: {safe_name}"}, status_code=404)
        label = xml_p.stem
    elif run_id:
        xml_p, label = _resolve_step6_xml_from_run(run_id, rel_file)
    else:
        return JSONResponse({"ok": False, "error": "请先选择当前任务、内置样例或上传本地 MusicXML"}, status_code=400)

    try:
        analysis = await asyncio.to_thread(
            analyze_musicxml_harmony,
            xml_p,
            style=style,
            granularity=granularity,
            key_granularity=key_gran,
            source_label=label,
            run_id=run_id,
        )
        save_analysis(analysis)
        aid = analysis["analysis_id"]
        return JSONResponse({
            "ok": True,
            "analysis": _step6_public_view(analysis),
            "xml_url": f"/api/step6/harmony/{aid}/xml",
        })
    except Exception as exc:
        return JSONResponse({"ok": False, "error": f"和声分析失败: {exc}"}, status_code=500)


@app.post("/api/step6/harmony/upload_analyze")
async def api_step6_harmony_upload_analyze(
    file: UploadFile = File(...),
    style: str = Form("classical"),
    granularity: str = Form("standard"),
    key_granularity: str = Form("macro"),
) -> JSONResponse:
    from app.step6_harmony.pipeline import analyze_musicxml_harmony, get_step6_store_dir, save_analysis

    raw = await file.read()
    if not raw:
        return JSONResponse({"ok": False, "error": "上传的 MusicXML 文件为空"}, status_code=400)
    orig_name = Path(file.filename or "score.musicxml").name
    ext = Path(orig_name).suffix.lower()
    if ext not in (".musicxml", ".xml", ".mxl"):
        return JSONResponse({"ok": False, "error": "仅支持 .musicxml / .xml / .mxl 乐谱文件"}, status_code=400)

    up_dir = get_step6_store_dir() / "_uploads"
    up_dir.mkdir(parents=True, exist_ok=True)
    saved_xml = up_dir / f"{uuid.uuid4().hex[:10]}_{orig_name}"
    saved_xml.write_bytes(raw)
    try:
        analysis = await asyncio.to_thread(
            analyze_musicxml_harmony,
            saved_xml,
            style=style.strip().lower(),
            granularity=granularity.strip().lower(),
            key_granularity=key_granularity.strip().lower(),
            source_label=Path(orig_name).stem,
        )
        save_analysis(analysis)
        aid = analysis["analysis_id"]
        return JSONResponse({
            "ok": True,
            "analysis": _step6_public_view(analysis),
            "xml_url": f"/api/step6/harmony/{aid}/xml",
        })
    except Exception as exc:
        return JSONResponse({"ok": False, "error": f"和声分析失败: {exc}"}, status_code=500)


@app.get("/api/step6/harmony/{analysis_id}")
def api_step6_harmony_get(analysis_id: str) -> JSONResponse:
    from app.step6_harmony.pipeline import get_step6_store_dir, load_analysis

    data = load_analysis(analysis_id)
    if not data:
        return JSONResponse({"ok": False, "error": "和声分析记录不存在"}, status_code=404)
    h_fp = get_step6_store_dir() / Path(str(data["analysis_id"])).name / "harmony.json"
    mtime = float(h_fp.stat().st_mtime) if h_fp.is_file() else 0.0
    return JSONResponse({
        "ok": True,
        "mtime": mtime,
        "analysis": _step6_public_view(data),
        "xml_url": f"/api/step6/harmony/{data['analysis_id']}/xml",
    })


_STEP6_WATCH_SYNCED: dict[str, dict[str, float]] = {}


@app.get("/api/step6/harmony/{analysis_id}/watch")
def api_step6_harmony_watch(analysis_id: str, since_mtime: float = 0.0) -> JSONResponse:
    """Lightweight real-time live-sync watcher for external Agent slice/critic/commentary outputs."""
    from app.step6_harmony.agent_cli import _snapshot_agent_file_mtimes, sync_live_agent_outputs
    from app.step6_harmony.pipeline import get_step6_store_dir, load_analysis

    safe_id = Path(str(analysis_id or "")).name
    store_dir = get_step6_store_dir() / safe_id
    h_fp = store_dir / "harmony.json"
    if not h_fp.is_file():
        return JSONResponse({"ok": False, "error": "和声分析记录不存在"}, status_code=404)

    h_mtime = float(h_fp.stat().st_mtime)
    agent_mtimes = _snapshot_agent_file_mtimes(store_dir)
    prev_snap = _STEP6_WATCH_SYNCED.get(safe_id)
    if prev_snap is None:
        has_newer_agent = any(mt > h_mtime + 1e-4 for mt in agent_mtimes.values())
    else:
        has_newer_agent = any(mt > prev_snap.get(k, h_mtime) + 1e-4 for k, mt in agent_mtimes.items())

    if has_newer_agent:
        res = sync_live_agent_outputs(safe_id)
        cur_mtime = float(res["mtime"])
        a_obj = res.get("analysis") or {}
        if isinstance(a_obj.get("_live_synced_files"), dict):
            _STEP6_WATCH_SYNCED[safe_id] = dict(a_obj["_live_synced_files"])
        changed = bool(res["merged"]) or (cur_mtime > float(since_mtime) + 1e-4)
        payload: dict[str, Any] = {
            "ok": True,
            "changed": changed,
            "mtime": cur_mtime,
            "live_status": res.get("live_status") or "",
        }
        if changed and a_obj:
            payload["analysis"] = _step6_public_view(a_obj)
        return JSONResponse(payload)

    if prev_snap is None:
        _STEP6_WATCH_SYNCED[safe_id] = dict(agent_mtimes)

    if float(since_mtime) > 0.0 and h_mtime > float(since_mtime) + 1e-4:
        data = load_analysis(safe_id)
        if not data:
            return JSONResponse({"ok": False, "error": "和声分析记录不存在"}, status_code=404)
        if isinstance(data.get("_live_synced_files"), dict):
            _STEP6_WATCH_SYNCED[safe_id] = dict(data["_live_synced_files"])
        from app.step6_harmony.agent_cli import _describe_live_progress
        return JSONResponse({
            "ok": True,
            "changed": True,
            "mtime": h_mtime,
            "live_status": _describe_live_progress(store_dir, data),
            "analysis": _step6_public_view(data),
        })

    return JSONResponse({
        "ok": True,
        "changed": False,
        "mtime": h_mtime,
        "live_status": "",
    })


@app.get("/api/step6/harmony/{analysis_id}/xml")
def api_step6_harmony_xml(analysis_id: str) -> FileResponse:
    from app.paths import fs_path
    from app.step6_harmony.pipeline import load_analysis

    data = load_analysis(analysis_id)
    if not data:
        raise HTTPException(status_code=404, detail="和声分析记录不存在")
    fp = fs_path(Path(str(data.get("xml_path") or "")))
    if not fp.is_file():
        raise HTTPException(status_code=404, detail="关联的原始 MusicXML 文件不存在")
    media = "application/vnd.recordare.musicxml" if fp.suffix.lower() == ".mxl" else "application/vnd.recordare.musicxml+xml"
    return FileResponse(path=str(fp), media_type=media, filename=fp.name, headers={"Cache-Control": "no-store"})


@app.post("/api/step6/harmony/{analysis_id}/regranulate")
async def api_step6_harmony_regranulate(analysis_id: str, payload: dict = Body(default_factory=dict)) -> JSONResponse:
    from app.step6_harmony.pipeline import load_analysis, regranulate_analysis, save_analysis

    data = load_analysis(analysis_id)
    if not data:
        return JSONResponse({"ok": False, "error": "和声分析记录不存在"}, status_code=404)
    gran = str((payload or {}).get("granularity") or "standard").strip().lower()
    if gran not in ("fine", "standard", "compact", "none"):
        return JSONResponse({"ok": False, "error": f"不支持的粒度档位: {gran}"}, status_code=400)
    xml_p = Path(str(data.get("xml_path") or ""))
    if not xml_p.is_file():
        return JSONResponse({"ok": False, "error": "关联 MusicXML 不存在"}, status_code=404)
    try:
        updated = await asyncio.to_thread(regranulate_analysis, data, xml_p, gran)
        save_analysis(updated)
        return JSONResponse({"ok": True, "analysis": _step6_public_view(updated)})
    except Exception as exc:
        return JSONResponse({"ok": False, "error": f"切换粒度失败: {exc}"}, status_code=500)


@app.post("/api/step6/harmony/{analysis_id}/restyle")
async def api_step6_harmony_restyle(analysis_id: str, payload: dict = Body(default_factory=dict)) -> JSONResponse:
    from app.step6_harmony.pipeline import load_analysis, restyle_analysis, save_analysis

    data = load_analysis(analysis_id)
    if not data:
        return JSONResponse({"ok": False, "error": "和声分析记录不存在"}, status_code=404)
    body = payload if isinstance(payload, dict) else {}
    new_style = str(body.get("style") or "classical").strip().lower()
    xml_p = Path(str(data.get("xml_path") or ""))
    if not xml_p.is_file():
        return JSONResponse({"ok": False, "error": "原始 MusicXML 文件不可用"}, status_code=404)
    try:
        updated = await asyncio.to_thread(restyle_analysis, data, xml_p, new_style)
        save_analysis(updated)
        return JSONResponse({"ok": True, "analysis": _step6_public_view(updated)})
    except Exception as exc:
        return JSONResponse({"ok": False, "error": f"切换分析模式失败: {exc}"}, status_code=500)


@app.post("/api/step6/harmony/{analysis_id}/edit_key")
async def api_step6_harmony_edit_key(analysis_id: str, payload: dict = Body(default_factory=dict)) -> JSONResponse:
    from app.step6_harmony.pipeline import apply_key_edit, load_analysis, save_analysis

    data = load_analysis(analysis_id)
    if not data:
        return JSONResponse({"ok": False, "error": "和声分析记录不存在"}, status_code=404)
    body = payload if isinstance(payload, dict) else {}
    xml_p = Path(str(data.get("xml_path") or ""))
    try:
        updated = await asyncio.to_thread(
            apply_key_edit,
            data,
            xml_p,
            seg_index=int(body.get("seg_index", 0)),
            key_tonic=str(body.get("key_tonic") or "C"),
            key_mode=str(body.get("key_mode") or "major"),
        )
        save_analysis(updated)
        return JSONResponse({"ok": True, "analysis": _step6_public_view(updated)})
    except Exception as exc:
        return JSONResponse({"ok": False, "error": f"修改调性失败: {exc}"}, status_code=400)


@app.post("/api/step6/harmony/{analysis_id}/edit_chord")
async def api_step6_harmony_edit_chord(analysis_id: str, payload: dict = Body(default_factory=dict)) -> JSONResponse:
    from app.step6_harmony.pipeline import apply_patches_to_analysis, load_analysis, save_analysis

    data = load_analysis(analysis_id)
    if not data:
        return JSONResponse({"ok": False, "error": "和声分析记录不存在"}, status_code=404)
    body = payload if isinstance(payload, dict) else {}
    xml_p = Path(str(data.get("xml_path") or ""))
    patch = {
        "ev_idx": int(body.get("ev_idx", -1)),
        "root": str(body.get("root") or ""),
        "quality": str(body.get("quality") or "M"),
        "bass": str(body.get("bass") or ""),
        "roman": str(body.get("roman") or ""),
        "chord_symbol": str(body.get("chord_symbol") or ""),
        "reason": "manual_edit",
    }
    try:
        updated = await asyncio.to_thread(apply_patches_to_analysis, data, xml_p, [patch])
        save_analysis(updated)
        return JSONResponse({"ok": True, "analysis": _step6_public_view(updated)})
    except Exception as exc:
        return JSONResponse({"ok": False, "error": f"修改和弦失败: {exc}"}, status_code=400)


@app.post("/api/step6/harmony/{analysis_id}/audit")
async def api_step6_harmony_audit(analysis_id: str, payload: dict = Body(default_factory=dict)) -> JSONResponse:
    from app.step6_harmony.agent_cli import (
        build_step6_agent_handoff_prompt,
        build_web_llm_batches,
        get_patch_audit_prompt_for_style,
        write_audit_dossier_file,
        write_modern_full_score_slices,
        write_modulation_summary_file,
    )
    from app.step6_harmony.pipeline import _annotate_measure_positions, load_analysis, save_analysis
    from app.step6_harmony.selective_audit import detect_suspicious_spans, run_llm_selective_audit

    data = load_analysis(analysis_id)
    if not data:
        return JSONResponse({"ok": False, "error": "和声分析记录不存在"}, status_code=404)
    body = payload if isinstance(payload, dict) else {}
    req_mode = str(body.get("mode") or "auto").strip().lower()
    xml_p = Path(str(data.get("xml_path") or ""))
    flagged = data.get("suspicious_spans") or []
    is_modern = str(data.get("style") or "classical").strip().lower() not in ("classical", "romantic")

    def _build_agent_response(msg: str) -> JSONResponse:
        mp, _ = write_modulation_summary_file(data)
        dp, full_dossier = write_audit_dossier_file(data)
        parts_n = int((data.get("score_meta") or {}).get("parts_count") or 1)
        chunk_b = 12 if is_modern else (24 if parts_n > 1 else 12)
        modern_rules_p, modern_slices = write_modern_full_score_slices(data, chunk_bars=chunk_b)
        handoff = build_step6_agent_handoff_prompt(
            data, mp, dp,
            modern_rules_path=modern_rules_p,
            modern_slices=modern_slices,
            compact=True,
        )
        task_md_path = dp.parent / "handoff_task.md"
        web_batches = build_web_llm_batches(
            data, full_dossier, modern_slices=modern_slices, max_chars=11500
        )
        return JSONResponse({
            "ok": True,
            "mode": "agent_dossier",
            "applied": False,
            "patches": [],
            "modulation_summary_path": str(mp),
            "dossier_path": str(dp),
            "handoff_task_path": str(task_md_path),
            "modern_rules_path": str(modern_rules_p) if modern_rules_p else "",
            "modern_slices_count": len(modern_slices or []),
            "handoff_prompt": handoff,
            "dossier": full_dossier,
            "system_prompt": get_patch_audit_prompt_for_style(data.get("style")),
            "web_batches": web_batches,
            "message": msg,
        })

    if req_mode == "agent":
        agent_msg = (
            "已生成新版全谱声学对位切片与序列两段全局终审指令（① 分片初算 → ② 上下半部平行对齐终审 → ③ 三层和声解说，全程免 API）。"
        )
        return await asyncio.to_thread(_build_agent_response, agent_msg)

    if not flagged:
        return JSONResponse({"ok": True, "mode": "none", "applied": False, "patches": [], "message": "未检出明显疑难和声片段；如需人工或外部 Agent 复查，请点击「外部 Agent 复核（免 API）」。"})

    try:
        res = await asyncio.to_thread(run_llm_selective_audit, data.get("events") or [], xml_p, flagged)
        if res.get("applied") and isinstance(res.get("events"), list):
            measures = (data.get("score_meta") or {}).get("measures") or []
            data["events"] = _annotate_measure_positions(res["events"], measures)
            data["suspicious_spans"] = detect_suspicious_spans(data["events"], xml_p, max_ratio=0.09)
            save_analysis(data)
            return JSONResponse({
                "ok": True,
                "mode": res["mode"],
                "applied": True,
                "patches": res.get("patches") or [],
                "message": res.get("message") or "",
                "analysis": _step6_public_view(data),
            })
        return await asyncio.to_thread(
            _build_agent_response,
            res.get("message") or "未启用外部 LLM API，已自动切换为外部 Agent 复核通道。",
        )
    except Exception as exc:
        return await asyncio.to_thread(
            _build_agent_response,
            f"API 调用失败（{exc}），已自动切换为免 API 的外部 Agent 复核通道。",
        )


@app.post("/api/step6/harmony/{analysis_id}/apply_audit")
async def api_step6_harmony_apply_audit(analysis_id: str, payload: dict = Body(default_factory=dict)) -> JSONResponse:
    from app.step6_harmony.agent_cli import merge_modern_events_into_analysis
    from app.step6_harmony.pipeline import (
        apply_key_edit,
        apply_patches_to_analysis,
        load_analysis,
        replace_key_segments,
        save_analysis,
    )
    from app.step6_harmony.selective_audit import parse_llm_patch_json

    data = load_analysis(analysis_id)
    if not data:
        return JSONResponse({"ok": False, "error": "和声分析记录不存在"}, status_code=404)
    body = payload if isinstance(payload, dict) else {}
    raw_patches = body.get("patches")
    key_segments: list[dict] = []
    key_edits: list[dict] = []
    patches: list[dict] = []
    modern_events: list[dict] = []

    def _strip_json_fences(txt: str) -> str:
        import re as _re
        s = txt.strip()
        m = _re.search(r"```(?:json)?\s*([\s\S]*?)```", s, _re.I)
        return m.group(1).strip() if m else s

    if isinstance(raw_patches, str):
        cleaned = _strip_json_fences(raw_patches)
        try:
            parsed_obj = json.loads(cleaned)
            if isinstance(parsed_obj, dict):
                if isinstance(parsed_obj.get("key_segments"), list):
                    key_segments = [x for x in parsed_obj["key_segments"] if isinstance(x, dict)]
                if isinstance(parsed_obj.get("key_edits"), list):
                    key_edits = [x for x in parsed_obj["key_edits"] if isinstance(x, dict)]
                if isinstance(parsed_obj.get("patches"), list):
                    patches = [x for x in parsed_obj["patches"] if isinstance(x, dict)]
                if isinstance(parsed_obj.get("events"), list):
                    modern_events = [x for x in parsed_obj["events"] if isinstance(x, dict)]
            elif isinstance(parsed_obj, list):
                if parsed_obj and isinstance(parsed_obj[0], dict) and ("measure" in parsed_obj[0] or "measure_index" in parsed_obj[0]) and "chord_symbol" in parsed_obj[0] and "ev_idx" not in parsed_obj[0]:
                    modern_events = [x for x in parsed_obj if isinstance(x, dict)]
                else:
                    patches = [x for x in parsed_obj if isinstance(x, dict)]
        except Exception:
            patches = parse_llm_patch_json(cleaned)
    elif isinstance(raw_patches, list):
        patches = [x for x in raw_patches if isinstance(x, dict)]
    if isinstance(body.get("events"), list):
        modern_events.extend(x for x in body["events"] if isinstance(x, dict))
    if isinstance(body.get("key_segments"), list):
        key_segments.extend(x for x in body["key_segments"] if isinstance(x, dict))
    if isinstance(body.get("key_edits"), list):
        key_edits.extend(x for x in body["key_edits"] if isinstance(x, dict))

    if not patches and not key_edits and not key_segments and not modern_events:
        return JSONResponse({"ok": False, "error": "未解析到有效的 JSON（支持 events、patches、key_segments 或 key_edits）"}, status_code=400)
    xml_p = Path(str(data.get("xml_path") or ""))
    batch_sm = body.get("start_measure")
    batch_em = body.get("end_measure")
    try:
        def _apply_all():
            cur = data
            applied_n = 0
            if key_segments:
                cur = replace_key_segments(cur, xml_p, key_segments)
                applied_n += len(key_segments)
            for ke in key_edits:
                if "seg_index" in ke and ke.get("key_tonic"):
                    cur = apply_key_edit(
                        cur,
                        xml_p,
                        seg_index=int(ke["seg_index"]),
                        key_tonic=str(ke["key_tonic"]),
                        key_mode=str(ke.get("key_mode") or "major"),
                    )
                    applied_n += 1
            if modern_events:
                cur, ev_n = merge_modern_events_into_analysis(
                    cur,
                    modern_events,
                    start_measure=int(batch_sm) if batch_sm is not None else None,
                    end_measure=int(batch_em) if batch_em is not None else None,
                )
                applied_n += ev_n
            if patches:
                cur = apply_patches_to_analysis(cur, xml_p, patches)
                applied_n += len(patches)
            return cur, applied_n

        updated, applied_n = await asyncio.to_thread(_apply_all)
        save_analysis(updated)
        return JSONResponse({
            "ok": True,
            "applied_count": applied_n,
            "analysis": _step6_public_view(updated),
        })
    except Exception as exc:
        return JSONResponse({"ok": False, "error": f"应用复核补丁失败: {exc}"}, status_code=400)


@app.post("/api/step6/harmony/{analysis_id}/commentary")
async def api_step6_harmony_commentary(analysis_id: str, payload: dict = Body(default_factory=dict)) -> JSONResponse:
    from app.step6_harmony.pipeline import load_analysis, save_analysis, set_commentary_on_analysis

    data = load_analysis(analysis_id)
    if not data:
        return JSONResponse({"ok": False, "error": "和声分析记录不存在"}, status_code=404)
    try:
        updated = set_commentary_on_analysis(data, payload)
        save_analysis(updated)
        return JSONResponse({"ok": True, "analysis": _step6_public_view(updated)})
    except Exception as exc:
        return JSONResponse({"ok": False, "error": f"写入和声解说失败：{exc}"}, status_code=400)


@app.get("/api/step6/harmony/{analysis_id}/export_json")
def api_step6_harmony_export_json(analysis_id: str) -> FileResponse:
    from app.step6_harmony.pipeline import get_step6_store_dir

    safe_id = Path(str(analysis_id or "")).name
    fp = get_step6_store_dir() / safe_id / "harmony.json"
    if not fp.is_file():
        raise HTTPException(status_code=404, detail="和声分析记录不存在")
    return FileResponse(path=str(fp), media_type="application/json", filename=f"notelens_harmony_{safe_id}.json")


def _step6_report_download_stem(data: dict, safe_id: str) -> str:
    import re
    raw_title = str((data.get("score_meta") or {}).get("title") or data.get("source_name") or safe_id).strip()
    cleaned = re.sub(r"[\\/:*?\"<>|\r\n]+", "_", raw_title).strip(" ._")
    return cleaned[:80] or safe_id


@app.get("/api/step6/harmony/{analysis_id}/report/html")
async def api_step6_harmony_report_html(
    analysis_id: str,
    refresh: bool = False,
    download: bool = False,
) -> FileResponse:
    from app.step6_harmony.pipeline import get_step6_store_dir, load_analysis
    from app.step6_harmony.report_exporter import export_step6_analysis_report

    safe_id = Path(str(analysis_id or "")).name
    data = load_analysis(safe_id)
    if not data:
        raise HTTPException(status_code=404, detail="和声分析记录不存在")

    base_dir = get_step6_store_dir() / safe_id
    harm_fp = base_dir / "harmony.json"
    html_fp = base_dir / "report" / "analysis_report.html"
    stale = (
        refresh
        or not html_fp.is_file()
        or (harm_fp.is_file() and harm_fp.stat().st_mtime > html_fp.stat().st_mtime + 0.5)
    )
    if stale:
        await asyncio.to_thread(export_step6_analysis_report, data, build_pdf=False)
    if not html_fp.is_file():
        raise HTTPException(status_code=500, detail="分析报告 HTML 生成失败")

    stem = _step6_report_download_stem(data, safe_id)
    if download:
        return FileResponse(
            path=str(html_fp),
            media_type="text/html; charset=utf-8",
            filename=f"{stem}_和声曲式分析报告.html",
        )
    return FileResponse(path=str(html_fp), media_type="text/html; charset=utf-8")


@app.get("/api/step6/harmony/{analysis_id}/report/pdf")
async def api_step6_harmony_report_pdf(
    analysis_id: str,
    refresh: bool = False,
):
    from app.step6_harmony.pipeline import get_step6_store_dir, load_analysis
    from app.step6_harmony.report_exporter import convert_html_to_pdf, export_step6_analysis_report

    safe_id = Path(str(analysis_id or "")).name
    data = load_analysis(safe_id)
    if not data:
        raise HTTPException(status_code=404, detail="和声分析记录不存在")

    base_dir = get_step6_store_dir() / safe_id
    harm_fp = base_dir / "harmony.json"
    html_fp = base_dir / "report" / "analysis_report.html"
    pdf_fp = base_dir / "report" / "analysis_report.pdf"

    needs_html = (
        refresh
        or not html_fp.is_file()
        or (harm_fp.is_file() and harm_fp.stat().st_mtime > html_fp.stat().st_mtime + 0.5)
    )
    needs_pdf = (
        needs_html
        or not pdf_fp.is_file()
        or pdf_fp.stat().st_size < 1024
        or (html_fp.is_file() and html_fp.stat().st_mtime > pdf_fp.stat().st_mtime + 0.5)
    )

    if needs_html:
        await asyncio.to_thread(export_step6_analysis_report, data, build_pdf=True)
    elif needs_pdf:
        await asyncio.to_thread(convert_html_to_pdf, html_fp, pdf_fp)

    if not pdf_fp.is_file() or pdf_fp.stat().st_size < 1024:
        return JSONResponse(
            {
                "ok": False,
                "error": "本机未检测到可用的 Edge/Chrome 无头打印引擎，请先打开 HTML 报告并使用右上角「浏览器打印 / 另存 PDF」导出。",
            },
            status_code=500,
        )

    stem = _step6_report_download_stem(data, safe_id)
    return FileResponse(
        path=str(pdf_fp),
        media_type="application/pdf",
        filename=f"{stem}_和声曲式分析报告.pdf",
    )



