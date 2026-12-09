"""Portable path resolution for NoteLens workbench.

Defaults cleanly to `<PROJECT_ROOT>/outputs/...` so fresh clones work out of the box
on Windows, macOS, and Linux. Optional local overrides can be set via environment
variables or a gitignored `.env.local` file in the repository root:

  NOTELENS_OUT_DIR          Base output directory (default: <repo>/outputs)
  NOTELENS_ROSTER_OUT_ROOT  Step 2-5 run directory root (default: <NOTELENS_OUT_DIR>/step2_roster)
  NOTELENS_HD_EXPORT_DIR    CamScanner HD export directory (default: <NOTELENS_OUT_DIR>/camscanner_hd)
  NOTELENS_BENCHMARK_JSON   Optional regression benchmark JSON path
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_ENV_LOADED = False


def load_local_env() -> None:
    """Load optional gitignored `.env.local` into `os.environ` without overriding existing vars."""
    global _ENV_LOADED
    if _ENV_LOADED:
        return
    _ENV_LOADED = True
    env_file = PROJECT_ROOT / ".env.local"
    if not env_file.is_file():
        return
    try:
        for raw in env_file.read_text(encoding="utf-8-sig").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v
    except Exception:
        pass


def get_outputs_root() -> Path:
    load_local_env()
    custom = (os.environ.get("NOTELENS_OUT_DIR") or os.environ.get("IKAYAS_OUT_DIR") or "").strip()
    base = Path(custom).expanduser() if custom else (PROJECT_ROOT / "outputs")
    base.mkdir(parents=True, exist_ok=True)
    return base


def get_roster_out_root() -> Path:
    load_local_env()
    custom = (os.environ.get("NOTELENS_ROSTER_OUT_ROOT") or os.environ.get("IKAYAS_ROSTER_OUT_ROOT") or "").strip()
    if custom:
        p = Path(custom).expanduser()
        if p.parent.exists():
            p.mkdir(parents=True, exist_ok=True)
            return p
    fallback = get_outputs_root() / "step2_roster"
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


def get_hd_export_dir() -> Path:
    load_local_env()
    custom = (os.environ.get("NOTELENS_HD_EXPORT_DIR") or os.environ.get("IKAYAS_HD_EXPORT_DIR") or "").strip()
    if custom:
        p = Path(custom).expanduser()
        if p.parent.exists():
            p.mkdir(parents=True, exist_ok=True)
            return p
    fallback = get_outputs_root() / "camscanner_hd"
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


def fs_path(p: Path | str) -> Path:
    """Return a Windows extended-length (\\\\?\\) Path when path length >= 240 chars on Windows,
    preventing Win32 MAX_PATH (260) Errno 2 failures on deeply nested user folders."""
    path_obj = Path(p)
    if os.name != "nt":
        return path_obj
    raw = str(path_obj)
    if raw.startswith("\\\\?\\"):
        return path_obj
    abs_s = os.path.abspath(raw)
    if len(abs_s) < 240:
        return path_obj
    if abs_s.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + abs_s[2:])
    return Path("\\\\?\\" + abs_s)


def safe_stem_cap(raw_stem: str, *, max_len: int = 40) -> str:
    """Cap run_dir / exported filename stems so full Windows paths stay comfortably below 260 chars."""
    cleaned = str(raw_stem or "").strip(" ._")
    if not cleaned:
        return "score"
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[:max_len].rstrip(" ._-") or "score"
