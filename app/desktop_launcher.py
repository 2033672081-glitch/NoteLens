"""Standalone Windows desktop window launcher for NoteLens (offline-ready, zero external browser required)."""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VENDOR_SRC = PROJECT_ROOT / "vendor" / "copisteria" / "src"

for _p in (str(PROJECT_ROOT), str(VENDOR_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")

# Under Windows pythonw.exe (no console), sys.stdout / sys.stderr are None, which crashes uvicorn's DefaultFormatter.
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")


def _find_free_port(preferred: int = 8000) -> int:
    for port in [preferred] + list(range(preferred + 1, preferred + 50)):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_server_ready(port: int, timeout_sec: float = 30.0) -> bool:
    url = f"http://127.0.0.1:{port}/api/weights/status"
    deadline = time.time() + timeout_sec
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    while time.time() < deadline:
        try:
            with opener.open(url, timeout=1.5) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.2)
    return False


def _find_chromium_app_browser() -> tuple[str, Path] | None:
    """Locate Edge or Chrome executable for standalone --app window fallback."""
    pf86 = os.environ.get("ProgramFiles(x86)", "")
    pf = os.environ.get("ProgramFiles", "")
    local = os.environ.get("LOCALAPPDATA", "")
    candidates: list[tuple[str, Path]] = []
    for base in (pf86, pf, local):
        if base:
            candidates.append(("edge", Path(base) / "Microsoft" / "Edge" / "Application" / "msedge.exe"))
    for base in (pf, pf86, local):
        if base:
            candidates.append(("chrome", Path(base) / "Google" / "Chrome" / "Application" / "chrome.exe"))
    for kind, path in candidates:
        if path.is_file():
            return kind, path
    return None


def _keep_server_alive(server_thread: threading.Thread | None = None) -> None:
    """Keep the local backend alive when the browser handed off to an existing process."""
    while server_thread is None or server_thread.is_alive():
        time.sleep(1.0)


def _launch_edge_app_fallback(
    url: str,
    server_thread: threading.Thread | None = None,
    handoff_threshold_sec: float = 8.0,
) -> None:
    found = _find_chromium_app_browser()
    if found is not None:
        kind, browser_path = found
        profile_dir = PROJECT_ROOT / "outputs" / f"_{kind}_app_profile"
        profile_dir.mkdir(parents=True, exist_ok=True)
        try:
            t0 = time.monotonic()
            proc = subprocess.Popen(
                [
                    str(browser_path),
                    f"--app={url}",
                    f"--user-data-dir={profile_dir}",
                    "--window-size=1420,900",
                    "--new-window",
                    "--no-first-run",
                    "--no-default-browser-check",
                ],
                close_fds=True,
            )
            proc.wait()
            elapsed = time.monotonic() - t0
            # Edge/Chrome Startup Boost or an already-running browser process often absorbs
            # the --app window and causes the spawned launcher process to exit immediately.
            # Never terminate the local backend when that handoff happens!
            if elapsed < handoff_threshold_sec:
                _keep_server_alive(server_thread)
            return
        except OSError:
            pass

    import webbrowser

    webbrowser.open(url)
    _keep_server_alive(server_thread)


def main() -> None:
    parser = argparse.ArgumentParser(description="NoteLens Standalone Desktop Launcher")
    parser.add_argument("--port", type=int, default=8000, help="Preferred local port")
    parser.add_argument("--headless", action="store_true", help="Run backend only without GUI window (for testing)")
    parser.add_argument("--port-file", type=str, default="", help="Write bound port number to this file once ready")
    args = parser.parse_args()

    log_dir = PROJECT_ROOT / "outputs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "desktop_launcher.log"

    try:
        import uvicorn
        from app.server import app as fastapi_app

        port = _find_free_port(args.port)
        config = uvicorn.Config(
            fastapi_app,
            host="127.0.0.1",
            port=port,
            log_level="warning",
            log_config=None,
            access_log=False,
        )
        server = uvicorn.Server(config)

        t = threading.Thread(target=server.run, daemon=True)
        t.start()

        if not _wait_server_ready(port, timeout_sec=35.0):
            raise RuntimeError(f"本地服务在 127.0.0.1:{port} 启动超时")

        if args.port_file:
            Path(args.port_file).write_text(str(port), encoding="utf-8")

        url = f"http://127.0.0.1:{port}"
        if args.headless:
            while t.is_alive():
                time.sleep(0.5)
            return

        try:
            import ctypes
            try:
                ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("NoteLens.Desktop")
            except Exception:
                pass

            import webview

            icon_path = PROJECT_ROOT / "app" / "static" / "notelens.ico"
            webview.settings["ALLOW_DOWNLOADS"] = True
            webview.create_window(
                "NoteLens",
                url=url,
                width=1420,
                height=900,
                min_size=(1024, 680),
                text_select=True,
            )
            wv_cache = PROJECT_ROOT / "outputs" / "_webview2_cache"
            wv_cache.mkdir(parents=True, exist_ok=True)
            webview.start(
                gui="edgechromium",
                private_mode=False,
                storage_path=str(wv_cache),
                icon=str(icon_path) if icon_path.is_file() else None,
            )
        except Exception as wv_exc:
            log_path.write_text(
                f"pywebview fallback ({wv_exc}):\n{traceback.format_exc()}\n",
                encoding="utf-8",
            )
            _launch_edge_app_fallback(url, server_thread=t)
        finally:
            server.should_exit = True
            time.sleep(0.25)
            os._exit(0)
    except Exception:
        log_path.write_text(traceback.format_exc(), encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
