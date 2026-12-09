"""Pre-flight model weights check and streaming downloader with progress state."""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

ROOT_DIR = Path(__file__).resolve().parent.parent
COPISTERIA_MODELS_DIR = ROOT_DIR / "vendor" / "copisteria" / "models"


@dataclass(frozen=True)
class WeightSpec:
    key: str
    label: str
    repo_id: str
    remote_path: str
    local_path: Path
    min_bytes: int


WEIGHT_SPECS: dict[str, WeightSpec] = {
    "evidence": WeightSpec(
        key="evidence",
        label="EvidenceNet 2M 上下文推理权重",
        repo_id="kobimusic/copista-28m",
        remote_path="evidence-2m.pt",
        local_path=COPISTERIA_MODELS_DIR / "evidence-2m.pt",
        min_bytes=1_000_000,
    ),
    "28m": WeightSpec(
        key="28m",
        label="Copista-28m 符号检测器权重",
        repo_id="kobimusic/copista-28m",
        remote_path="small/v7_obj-recall-30m_best.pt",
        local_path=COPISTERIA_MODELS_DIR / "small" / "v7_obj-recall-30m_best.pt",
        min_bytes=10_000_000,
    ),
    "2m": WeightSpec(
        key="2m",
        label="Copista-2m 轻量检测器权重",
        repo_id="kobimusic/copista-2m",
        remote_path="small/v7_obj-recall_best.pt",
        local_path=COPISTERIA_MODELS_DIR / "small" / "v7_obj-recall_best.pt",
        min_bytes=1_000_000,
    ),
}

_LOCK = threading.RLock()
_DL_STATE: dict[str, Any] = {
    "downloading": False,
    "target_detector": "",
    "current_file": "",
    "file_index": 0,
    "file_count": 0,
    "downloaded_bytes": 0,
    "total_bytes": 0,
    "overall_downloaded_bytes": 0,
    "overall_total_bytes": 0,
    "progress_pct": 0.0,
    "error": "",
    "message": "",
}


def required_keys_for_detector(detector: str) -> list[str]:
    if detector == "all":
        return ["evidence", "28m", "2m"]
    det = "2m" if detector == "2m" else "28m"
    return ["evidence", det]


def _is_present(spec: WeightSpec) -> tuple[bool, int]:
    if not spec.local_path.is_file():
        return False, 0
    size = spec.local_path.stat().st_size
    return size >= spec.min_bytes, size


def get_weights_status(detector: str = "28m") -> dict[str, Any]:
    req_keys = required_keys_for_detector(detector)
    items: list[dict[str, Any]] = []
    missing: list[str] = []
    total_ready_bytes = 0

    for k, spec in WEIGHT_SPECS.items():
        ok, size = _is_present(spec)
        required = k in req_keys
        if required and not ok:
            missing.append(spec.remote_path)
        if required and ok:
            total_ready_bytes += size
        items.append(
            {
                "key": spec.key,
                "label": spec.label,
                "remote_path": spec.remote_path,
                "local_path": str(spec.local_path),
                "required": required,
                "present": ok,
                "size_bytes": size,
                "size_mb": round(size / (1024 * 1024), 1) if size > 0 else 0.0,
            }
        )

    with _LOCK:
        dl = dict(_DL_STATE)

    return {
        "detector": detector,
        "ready": len(missing) == 0,
        "missing": missing,
        "total_ready_mb": round(total_ready_bytes / (1024 * 1024), 1),
        "files": items,
        "download": dl,
    }


def _resolve_url(spec: WeightSpec, hf_endpoint: str) -> str:
    base = (hf_endpoint or os.environ.get("HF_ENDPOINT", "") or "https://huggingface.co").strip().rstrip("/")
    if not base.startswith(("http://", "https://")):
        base = "https://" + base
    return f"{base}/{spec.repo_id}/resolve/main/{spec.remote_path}"


def _download_worker(keys: list[str], hf_endpoint: str) -> None:
    specs_to_get = [WEIGHT_SPECS[k] for k in keys if not _is_present(WEIGHT_SPECS[k])[0]]
    if not specs_to_get:
        with _LOCK:
            _DL_STATE.update(
                {
                    "downloading": False,
                    "progress_pct": 100.0,
                    "error": "",
                    "message": "所需模型权重已全部就绪",
                }
            )
        return

    timeout = httpx.Timeout(30.0, read=180.0)
    try:
        with httpx.Client(follow_redirects=True, timeout=timeout) as client:
            # Probe content lengths first for an accurate overall progress bar
            sizes: list[int] = []
            for spec in specs_to_get:
                url = _resolve_url(spec, hf_endpoint)
                cl = 0
                try:
                    hr = client.head(url)
                    if hr.status_code < 400:
                        cl = int(hr.headers.get("content-length", "0") or "0")
                except Exception:
                    cl = 0
                sizes.append(cl)

            overall_total = sum(sizes)
            overall_done = 0

            for idx, spec in enumerate(specs_to_get, start=1):
                url = _resolve_url(spec, hf_endpoint)
                spec.local_path.parent.mkdir(parents=True, exist_ok=True)
                part_path = spec.local_path.with_suffix(spec.local_path.suffix + ".part")
                if part_path.exists():
                    part_path.unlink()

                with _LOCK:
                    _DL_STATE.update(
                        {
                            "current_file": spec.remote_path,
                            "file_index": idx,
                            "file_count": len(specs_to_get),
                            "downloaded_bytes": 0,
                            "total_bytes": sizes[idx - 1],
                            "overall_total_bytes": overall_total,
                            "message": f"正在下载 ({idx}/{len(specs_to_get)})：{spec.remote_path}",
                        }
                    )

                file_done = 0
                with client.stream("GET", url) as resp:
                    resp.raise_for_status()
                    file_total = int(resp.headers.get("content-length", "0") or "0") or sizes[idx - 1]
                    if sizes[idx - 1] == 0 and file_total > 0:
                        sizes[idx - 1] = file_total
                        overall_total = sum(sizes)

                    with part_path.open("wb") as fh:
                        for chunk in resp.iter_bytes(chunk_size=262_144):
                            if not chunk:
                                continue
                            fh.write(chunk)
                            file_done += len(chunk)
                            cur_overall = overall_done + file_done
                            if overall_total > 0:
                                pct = min(99.9, round(cur_overall * 100.0 / overall_total, 1))
                            elif file_total > 0:
                                pct = min(99.9, round(file_done * 100.0 / file_total, 1))
                            else:
                                pct = 0.0
                            with _LOCK:
                                _DL_STATE.update(
                                    {
                                        "downloaded_bytes": file_done,
                                        "total_bytes": file_total,
                                        "overall_downloaded_bytes": cur_overall,
                                        "overall_total_bytes": overall_total,
                                        "progress_pct": pct,
                                    }
                                )

                if file_done < spec.min_bytes:
                    part_path.unlink(missing_ok=True)
                    raise RuntimeError(f"下载文件体积异常偏小（{file_done} bytes）：{spec.remote_path}")

                from app.step4_omr.schema import safe_replace

                safe_replace(part_path, spec.local_path)
                overall_done += file_done

        with _LOCK:
            _DL_STATE.update(
                {
                    "downloading": False,
                    "progress_pct": 100.0,
                    "error": "",
                    "message": "模型权重下载完成",
                }
            )
    except Exception as exc:
        with _LOCK:
            _DL_STATE.update(
                {
                    "downloading": False,
                    "error": str(exc),
                    "message": f"下载失败: {exc}",
                }
            )


def start_weights_download(detector: str = "28m", hf_endpoint: str = "") -> dict[str, Any]:
    req_keys = required_keys_for_detector(detector)
    already = False
    with _LOCK:
        if _DL_STATE["downloading"]:
            already = True
        else:
            _DL_STATE.update(
                {
                    "downloading": True,
                    "target_detector": detector,
                    "current_file": "",
                    "file_index": 0,
                    "file_count": len(req_keys),
                    "downloaded_bytes": 0,
                    "total_bytes": 0,
                    "overall_downloaded_bytes": 0,
                    "overall_total_bytes": 0,
                    "progress_pct": 0.0,
                    "error": "",
                    "message": "正在连接下载源...",
                }
            )

    if already:
        return {"started": False, "reason": "already_downloading", "status": get_weights_status(detector)}

    th = threading.Thread(target=_download_worker, args=(req_keys, hf_endpoint), daemon=True)
    th.start()
    return {"started": True, "status": get_weights_status(detector)}
