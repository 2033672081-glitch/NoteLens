import unittest
from pathlib import Path
from unittest import mock

from app import desktop_launcher


class TestDesktopLauncherFallback(unittest.TestCase):
    def test_fast_browser_handoff_keeps_backend_alive(self):
        fake_proc = mock.MagicMock()
        fake_proc.wait.return_value = 0

        with (
            mock.patch.object(
                desktop_launcher,
                "_find_chromium_app_browser",
                return_value=("edge", Path("C:/Fake/msedge.exe")),
            ),
            mock.patch.object(desktop_launcher.subprocess, "Popen", return_value=fake_proc) as popen_mock,
            mock.patch.object(desktop_launcher.time, "monotonic", side_effect=[100.0, 100.3]),
            mock.patch.object(desktop_launcher, "_keep_server_alive") as keep_alive_mock,
        ):
            fake_thread = mock.MagicMock()
            desktop_launcher._launch_edge_app_fallback("http://127.0.0.1:8000", server_thread=fake_thread)
            popen_mock.assert_called_once()
            keep_alive_mock.assert_called_once_with(fake_thread)

    def test_normal_browser_window_close_exits_cleanly(self):
        fake_proc = mock.MagicMock()
        fake_proc.wait.return_value = 0

        with (
            mock.patch.object(
                desktop_launcher,
                "_find_chromium_app_browser",
                return_value=("chrome", Path("C:/Fake/chrome.exe")),
            ),
            mock.patch.object(desktop_launcher.subprocess, "Popen", return_value=fake_proc),
            mock.patch.object(desktop_launcher.time, "monotonic", side_effect=[100.0, 165.0]),
            mock.patch.object(desktop_launcher, "_keep_server_alive") as keep_alive_mock,
        ):
            fake_thread = mock.MagicMock()
            desktop_launcher._launch_edge_app_fallback("http://127.0.0.1:8000", server_thread=fake_thread)
            keep_alive_mock.assert_not_called()

    def test_no_chromium_browser_uses_default_webbrowser_and_keeps_alive(self):
        with (
            mock.patch.object(desktop_launcher, "_find_chromium_app_browser", return_value=None),
            mock.patch("webbrowser.open") as wb_open,
            mock.patch.object(desktop_launcher, "_keep_server_alive") as keep_alive_mock,
        ):
            fake_thread = mock.MagicMock()
            desktop_launcher._launch_edge_app_fallback("http://127.0.0.1:8000", server_thread=fake_thread)
            wb_open.assert_called_once_with("http://127.0.0.1:8000")
            keep_alive_mock.assert_called_once_with(fake_thread)


if __name__ == "__main__":
    unittest.main()
