"""The interface in a real browser: changing telescope, errors, a restarted server, a reload.

Needs Playwright: ``pip install -e ".[browser]"`` and ``playwright install chromium``. Set
``PLANNER_CHROME=/usr/bin/google-chrome`` to use an installed browser instead.
"""

from __future__ import annotations

import io
import json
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
        context = browser.new_context(viewport={"width": 1600, "height": 1000})
        page = context.new_page()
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


def open_sky_models(page):
    picker = "[data-section=models] input[type=file]:not([webkitdirectory])"
    if not page.locator(picker).count():
        page.locator("[data-section=models] .section-head").click()
    return picker


def add_file(page):
    picker = open_sky_models(page)
    catalogue = {"name": "mine.csv", "mimeType": "text/csv", "buffer": b"ra,dec,i\n150,-30,0.01\n"}
    page.locator(picker).set_input_files(catalogue)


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


def test_two_tabs_do_not_share_their_sky_models(page, server):
    """The last plan is offered while its own tab is still open."""
    uploaded = page.locator(".model-row", has_text="mine.csv").get_by_role("checkbox")
    expect(page.locator(RMS)).to_contain_text("Jy/b")
    add_file(page)
    expect(uploaded).to_be_checked()
    page.wait_for_timeout(1000)

    second = page.context.new_page()
    second.goto(server.url)
    second.get_by_test_id("last-plan").get_by_role("button", name="Open it").click()
    expect(second.get_by_test_id("session-import-notice")).to_contain_text("mine.csv")
    add_file(second)
    other = second.locator(".model-row", has_text="mine.csv").get_by_role("checkbox")
    other.click()
    expect(other).not_to_be_checked()
    second.wait_for_timeout(1000)
    sessions = [
        json.loads(tab.evaluate("sessionStorage.getItem('skasim-planner.plan')"))["sessionId"]
        for tab in (page, second)
    ]
    assert sessions[0] and sessions[1] and sessions[0] != sessions[1]
    # A reload is still the same tab, with its files.
    page.reload()
    expect(page.locator(RMS)).to_contain_text("Jy/b")
    open_sky_models(page)
    expect(uploaded).to_be_checked()
    expect(page.get_by_test_id("session-import-notice")).to_have_count(0)


def test_missing_files_are_asked_for_until_dismissed(page, server):
    notice = page.get_by_test_id("session-import-notice")
    expect(page.locator(RMS)).to_contain_text("Jy/b")
    add_file(page)
    expect(page.locator(".model-row", has_text="mine.csv")).to_have_count(1)
    page.wait_for_timeout(1000)
    server.stop()
    server.start()
    for _ in range(2):
        page.reload()
        expect(notice).to_contain_text("mine.csv")
        page.wait_for_timeout(1000)
    notice.get_by_role("button", name="Dismiss").click()
    page.wait_for_timeout(1000)
    page.reload()
    expect(page.locator(RMS)).to_contain_text("Jy/b")
    expect(notice).to_have_count(0)


def test_config_draft_and_a_changed_plan(page):
    editor = page.locator("textarea.code-input").first
    expect(page.locator(RMS)).to_contain_text("Jy/b")
    page.get_by_role("tab", name="Config").click()
    expect(editor).to_have_value(re.compile("SKA-MID-AAstar"))
    original = editor.input_value()
    editor.fill(original + " ")
    editor.fill(original)  # undone by hand: not a draft
    choose(page, "MeerKAT")
    expect(editor).to_have_value(re.compile("MeerKAT"))

    editor.fill(editor.input_value().replace('"clean_iterations": 10000', '"clean_iterations": 77'))
    choose(page, "VLA")
    page.get_by_role("button", name=re.compile("Download run bundle")).click()
    expect(page.get_by_text("Apply or discard the edits first")).to_be_visible()
    page.get_by_role("button", name="Apply to plan").click()
    expect(editor).to_have_value(re.compile(r'"VLA"[\s\S]*"clean_iterations": 77'))
