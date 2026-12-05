#!/usr/bin/env python3
"""Capture documentation screenshots of skasim-planner using system Chrome via Playwright.

Run with a Python environment that has ``playwright`` and ``pillow`` installed (e.g. a
separate docs venv) while pointing ``--server-python`` at the project venv:

    /path/to/docs-venv/bin/python scripts/docs_screenshots.py \
        --port 8785 \
        --server-python /path/to/project/.venv/bin/python
"""

from __future__ import annotations

import argparse
import io
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from PIL import Image
from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = ROOT / "docs" / "assets" / "screenshots"
DEFAULT_CHROME = "/usr/bin/google-chrome"
VIEWPORT = {"width": 1600, "height": 1000}


def wait_for_health(url: str, timeout_s: float = 30.0) -> None:
    deadline = time.monotonic() + timeout_s
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/api/health", timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except Exception as exc:
            last_err = exc
        time.sleep(0.25)
    raise RuntimeError(f"Server did not become healthy at {url}: {last_err}")


def wait_idle(
    page: Page, *, pre_ms: int = 300, extra_ms: int = 400, timeout_ms: int = 45000
) -> None:
    """Wait past React debounces until sync status is idle with no pending placeholders."""
    if pre_ms > 0:
        page.wait_for_timeout(pre_ms)
    page.wait_for_function(
        """() => {
            const dot = document.querySelector('.sync-dot');
            const busyPill = document.querySelector('.busy-pill');
            if (!dot || dot.classList.contains('busy') || busyPill) return false;
            const text = document.body.innerText || '';
            if (text.includes('Updating preview') || text.includes('computing…')) return false;
            return true;
        }""",
        timeout=timeout_ms,
    )
    page.wait_for_timeout(extra_ms)


def save_webp(page: Page, out_path: Path, *, quality: int = 86) -> int:
    raw = page.screenshot(type="png")
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    img.save(out_path, format="WEBP", quality=quality, method=6)
    size = out_path.stat().st_size
    if size > 390_000:
        img.save(out_path, format="WEBP", quality=76, method=6)
        size = out_path.stat().st_size
    print(f"  saved {out_path.name} ({size / 1024:.1f} KiB)", flush=True)
    return size


def set_section_open(page: Page, section: str, want_open: bool) -> None:
    sec = page.locator(f'section[data-section="{section}"]')
    head = sec.locator("button.section-head")
    expanded = head.get_attribute("aria-expanded") == "true"
    if expanded != want_open:
        head.click()
        page.wait_for_timeout(150)


def capture_all(url: str, out_dir: Path, chrome_path: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=chrome_path,
            headless=True,
            args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-webgl"],
        )
        context = browser.new_context(viewport=VIEWPORT, device_scale_factor=1)
        page = context.new_page()
        page.goto(url, wait_until="networkidle")
        # Wait for initial sky preview and estimate to finish
        page.wait_for_selector(".sky-overlay-canvas", timeout=30000)
        wait_idle(page, extra_ms=600)

        # 1. Full UI overview (light theme)
        save_webp(page, out_dir / "01-overview-light.webp")

        # 2. Full UI overview (dark theme)
        page.get_by_label("Toggle theme").click()
        page.wait_for_timeout(300)
        save_webp(page, out_dir / "02-overview-dark.webp")
        # Back to light theme for remaining screenshots
        page.get_by_label("Toggle theme").click()
        page.wait_for_timeout(250)

        # 3. Sky preview zoomed into FR II radio galaxy with docked Display inspector open
        page.get_by_label("Toggle results column").click()
        page.wait_for_timeout(200)
        page.get_by_label("Centre on model").select_option(label="FR II radio galaxy")
        wait_idle(page, pre_ms=400, extra_ms=600)
        save_webp(page, out_dir / "03-sky-frii-zoom.webp")
        page.get_by_label("Toggle results column").click()
        page.wait_for_timeout(200)

        # 4. Sky preview zoomed out below 1x (0.5x) showing sources outside the imaged FoV box
        page.get_by_label("Fit whole field").click()
        wait_idle(page, pre_ms=350, extra_ms=400)
        page.get_by_label("Zoom out").click()
        wait_idle(page, pre_ms=400, extra_ms=500)
        save_webp(page, out_dir / "04-sky-zoom-out.webp")

        # 5. Sky preview PB-corrected view at 0.5x (shows circular 20% PB cutoff mask & PB rings)
        page.get_by_label("PB-corrected view").click()
        wait_idle(page, pre_ms=400, extra_ms=500)
        save_webp(page, out_dir / "05-sky-pb-corrected.webp")
        # Turn PB-corrected off and return to 1x
        page.get_by_label("PB-corrected view").click()
        page.get_by_label("Fit whole field").click()
        wait_idle(page, pre_ms=350, extra_ms=400)

        # 6. Setup panel: Target & sky models + Imaging passes
        for sec in ("telescope", "observation", "time", "noise", "effects"):
            set_section_open(page, sec, False)
        set_section_open(page, "models", True)
        set_section_open(page, "imaging", True)
        page.wait_for_timeout(300)
        save_webp(page, out_dir / "06-setup-models-imaging.webp")

        # 7. Setup panel: Noise & engine + Imaging effects (Smearing, CLEAN residuals, Cal errors)
        set_section_open(page, "models", False)
        set_section_open(page, "imaging", False)
        set_section_open(page, "noise", True)
        set_section_open(page, "effects", True)
        effects = page.locator('section[data-section="effects"]')
        effects.get_by_text("Realistic smearing").click()
        wait_idle(page, pre_ms=350, extra_ms=400)
        effects.get_by_text("CLEAN residuals").click()
        wait_idle(page, pre_ms=400, extra_ms=500)
        effects.get_by_text("Calibration errors").click()
        wait_idle(page, pre_ms=500, extra_ms=700, timeout_ms=60000)
        # Scroll setup panel to bottom so Imaging effects controls are fully visible
        page.locator(".setup-panel").evaluate("el => { el.scrollTop = el.scrollHeight; }")
        page.wait_for_timeout(300)
        save_webp(page, out_dir / "07-setup-imaging-effects.webp")
        # Turn off heavy effects before switching tabs
        effects.get_by_text("Calibration errors").click()
        effects.get_by_text("CLEAN residuals").click()
        effects.get_by_text("Realistic smearing").click()
        wait_idle(page, pre_ms=350, extra_ms=300)

        # Restore default open sections on setup panel
        for sec, want in (
            ("telescope", True),
            ("observation", True),
            ("time", True),
            ("models", False),
            ("imaging", False),
            ("noise", False),
            ("effects", False),
        ):
            set_section_open(page, sec, want)
        page.locator(".setup-panel").evaluate("el => { el.scrollTop = 0; }")

        # 8. Array & PSF tab
        page.get_by_role("tab", name="Array & PSF").click()
        wait_idle(page, pre_ms=500, extra_ms=700)
        save_webp(page, out_dir / "08-array-psf.webp")

        # 9. Beam & track tab
        page.get_by_role("tab", name="Beam & track").click()
        wait_idle(page, extra_ms=500)
        save_webp(page, out_dir / "09-beam-track.webp")

        # 10. Spectrum tab
        page.get_by_role("tab", name="Spectrum").click()
        wait_idle(page, extra_ms=500)
        save_webp(page, out_dir / "10-spectrum.webp")

        # 11. Config tab
        page.get_by_role("tab", name="Config").click()
        wait_idle(page, extra_ms=500)
        save_webp(page, out_dir / "11-config-export.webp")

        # 12. Sky preview with synthetic extragalactic background sources added (50% PB, 300 src)
        page.get_by_role("tab", name="Sky").click()
        wait_idle(page, extra_ms=400)
        for sec in ("telescope", "observation", "time", "imaging", "noise", "effects"):
            set_section_open(page, sec, False)
        set_section_open(page, "models", True)
        models_sec = page.locator('section[data-section="models"]')
        models_sec.get_by_label(
            "Background field diameter (fraction of primary-beam FWHM)"
        ).select_option("0.5")
        models_sec.get_by_role("button", name="Add background sources").click()
        wait_idle(page, pre_ms=500, extra_ms=600)
        page.locator(".setup-panel").evaluate("el => { el.scrollTop = 0; }")
        page.wait_for_timeout(250)
        save_webp(page, out_dir / "12-sky-background-sources.webp")

        browser.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8785)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--chrome", default=DEFAULT_CHROME)
    parser.add_argument(
        "--server-python",
        default=sys.executable,
        help="Python executable used to launch `python -m skasim_planner.cli serve`.",
    )
    parser.add_argument(
        "--src-dir",
        type=Path,
        default=ROOT / "src",
        help="Source directory added to PYTHONPATH when starting the server.",
    )
    args = parser.parse_args()

    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{args.src_dir}{os.pathsep}{existing_pp}" if existing_pp else str(args.src_dir)
    )

    cmd = [
        args.server_python,
        "-m",
        "skasim_planner.cli",
        "serve",
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--no-browser",
        "--threads",
        "4",
    ]
    print(f"Starting server on {args.host}:{args.port}...", flush=True)
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    url = f"http://{args.host}:{args.port}"
    try:
        wait_for_health(url, timeout_s=30.0)
        print(f"Server ready (PID {proc.pid}). Capturing screenshots...", flush=True)
        capture_all(url, args.out_dir, args.chrome)
    finally:
        print(f"Stopping server PID {proc.pid}...", flush=True)
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        print(f"Server stopped (exit {proc.returncode}).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
