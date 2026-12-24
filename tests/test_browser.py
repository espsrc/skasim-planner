"""The interface in a real browser: changing telescope, errors, a restarted server, a reload.

Needs Playwright: ``pip install -e ".[browser]"`` and ``playwright install chromium``. Set
``PLANNER_CHROME=/usr/bin/google-chrome`` to use an installed browser instead.
"""

from __future__ import annotations

import io
import os
import re
import socket
import subprocess
import sys
import time
import urllib.request
import zipfile

import pytest

playwright = pytest.importorskip("playwright.sync_api")
expect = playwright.expect
expect.set_options(timeout=30_000)


class Server:
    """A planner of its own, on a free port, that a test can restart."""

    def __init__(self, log):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.log = log
        self.start()

    def start(self):
        command = [sys.executable, "-m", "skasim_planner", "serve", "--port", str(self.port)]
        self.process = subprocess.Popen(
            [*command, "--no-browser"], stdout=self.log, stderr=subprocess.STDOUT
        )
        for _ in range(150):
            try:
                urllib.request.urlopen(f"{self.url}/api/health", timeout=2).close()
                return
            except OSError:
                time.sleep(0.2)
        raise RuntimeError("the planner server did not start")

    def stop(self):
        self.process.terminate()
        self.process.wait(20)


@pytest.fixture
def server(tmp_path):
    with open(tmp_path / "server.log", "w") as log:
        server = Server(log)
        yield server
        server.stop()


@pytest.fixture
def page(server):
    with playwright.sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=os.environ.get("PLANNER_CHROME") or None,
            args=["--no-sandbox", "--disable-dev-shm-usage"],
        )
        page = browser.new_page(viewport={"width": 1600, "height": 1000}, accept_downloads=True)
        page.set_default_timeout(30_000)
        crashes = []
        page.on("pageerror", lambda error: crashes.append(str(error)))
        page.goto(server.url)
        yield page
        browser.close()
    assert not crashes


RMS = ".rail-hero-value"


def choose(page, telescope):
    page.locator("[data-section=telescope]").get_by_role("button", name=telescope).click()


def test_a_failed_estimate_leaves_no_old_numbers(page):
    expect(page.locator(RMS)).to_contain_text("Jy/b")
    choose(page, "VLA")
    expect(page.locator(".plan-tel-sub")).to_contain_text("27")
    expect(page.locator(RMS)).to_contain_text("Jy/b")

    choose(page, "e-MERLIN")  # the default target stays at 7 deg there
    banner = page.locator(".error-banner")
    expect(banner).to_contain_text("minimum elevation")
    expect(page.locator(RMS)).to_have_text("—")

    banner.get_by_role("button", name="Move target to Dec +23°").click()
    expect(page.locator(RMS)).to_contain_text("Jy/b")
    expect(banner).to_have_count(0)


def test_bundle_after_the_server_was_restarted(page, server):
    expect(page.locator(RMS)).to_contain_text("Jy/b")
    server.stop()
    server.start()
    page.get_by_role("tab", name="Config").click()
    with page.expect_download() as download:
        page.get_by_role("button", name=re.compile("Download run bundle")).click()
    with open(download.value.path(), "rb") as file:
        names = zipfile.ZipFile(io.BytesIO(file.read())).namelist()
    assert "skasim-plan/skasim-plan.json" in names
    assert sum(name.startswith("skasim-plan/models/") for name in names) == 4


def test_the_plan_survives_a_reload(page):
    expect(page.locator(RMS)).to_contain_text("Jy/b")
    choose(page, "MeerKAT")
    expect(page.locator(".plan-tel-sub")).to_have_text(re.compile("^64 "))
    expect(page.locator(RMS)).to_contain_text("Jy/b")
    page.wait_for_timeout(1000)  # the plan is saved half a second after the last change
    page.reload()
    expect(page.locator(".plan-tel-sub")).to_have_text(re.compile("^64 "))
    expect(page.locator(RMS)).to_contain_text("Jy/b")
