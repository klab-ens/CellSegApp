"""
desktop_launcher.py
--------------------
Runs this Streamlit app as a standalone desktop application: a native
OS window (no browser, no URL bar, no "localhost:8501" to remember),
using pywebview to display the app's own local Streamlit server.

This does not change how the app itself works -- app.py and everything
in src/ are completely unmodified. This script only adds a thin
launcher on top: it starts `streamlit run app.py` as a background
process on an unused local port, waits until the server responds to
health checks, opens a native window pointing at it, and shuts the
server down cleanly when that window is closed.

Usage:
    python desktop_launcher.py

To build a single distributable executable (no Python installation
required on the end user's machine), see the "Desktop app" section of
README.md for PyInstaller instructions -- that step is a separate,
platform-specific build process not exercised by this script itself.

Internet access is only ever needed the *first* time a segmentation
backend is used (to download Cellpose-SAM's and/or VitaminP's
pretrained weights, which are then cached locally). This launcher
itself makes no network calls -- it only starts a local server on
127.0.0.1 and points a local window at it.
"""

from __future__ import annotations

import atexit
import contextlib
import socket
import subprocess
import sys
import time
from pathlib import Path

APP_PATH = Path(__file__).parent / "app.py"
WINDOW_TITLE = "Quantitative Cell Segmentation"
WINDOW_WIDTH = 1400
WINDOW_HEIGHT = 900
HEALTH_CHECK_TIMEOUT_S = 60
HEALTH_CHECK_INTERVAL_S = 0.25


def _find_free_port() -> int:
    """Ask the OS for an unused local port.

    Avoids hardcoding a port (e.g. Streamlit's default 8501), which
    could already be in use by another instance of this app or an
    unrelated program on the user's machine.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_for_server(port: int, timeout_s: float) -> bool:
    """Poll the Streamlit server's health endpoint until it responds.

    Args:
        port: The local port the server was started on.
        timeout_s: Maximum time to wait before giving up.

    Returns:
        True once the server responds successfully; False if
        ``timeout_s`` elapses first (the caller should not open a
        window in that case -- something is wrong with the server).
    """
    import urllib.request

    deadline = time.time() + timeout_s
    url = f"http://127.0.0.1:{port}/_stcore/health"
    while time.time() < deadline:
        with contextlib.suppress(Exception):
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return True
        time.sleep(HEALTH_CHECK_INTERVAL_S)
    return False


def _start_streamlit_server(port: int) -> subprocess.Popen:
    """Launch `streamlit run app.py` as a background process.

    Returns:
        The running subprocess (the caller is responsible for
        terminating it -- see ``main``'s cleanup handling).
    """
    return subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(APP_PATH),
            "--server.port",
            str(port),
            "--server.headless",
            "true",
            "--browser.gatherUsageStats",
            "false",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def main() -> None:
    if not APP_PATH.exists():
        print(f"Could not find {APP_PATH} -- run this script from the project root.")
        sys.exit(1)

    port = _find_free_port()
    print(f"Starting local server on port {port}...")
    server_process = _start_streamlit_server(port)

    def _cleanup() -> None:
        if server_process.poll() is None:
            server_process.terminate()
            with contextlib.suppress(Exception):
                server_process.wait(timeout=5)
            if server_process.poll() is None:
                server_process.kill()

    atexit.register(_cleanup)

    if not _wait_for_server(port, HEALTH_CHECK_TIMEOUT_S):
        print(
            f"The local server did not respond within {HEALTH_CHECK_TIMEOUT_S}s. "
            "Check that dependencies are installed correctly "
            "(pip install -r requirements.txt)."
        )
        _cleanup()
        sys.exit(1)

    print("Server ready -- opening window.")

    try:
        import webview
    except ImportError:
        print(
            "The 'pywebview' package is required for the desktop window. "
            "Install with: pip install pywebview"
        )
        _cleanup()
        sys.exit(1)

    webview.create_window(
        WINDOW_TITLE,
        f"http://127.0.0.1:{port}",
        width=WINDOW_WIDTH,
        height=WINDOW_HEIGHT,
    )
    # Blocks until the window is closed by the user; _cleanup() (via
    # atexit) then shuts the background Streamlit server down.
    webview.start()


if __name__ == "__main__":
    main()
