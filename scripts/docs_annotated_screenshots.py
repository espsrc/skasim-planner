#!/usr/bin/env python3
"""Annotated documentation screenshots of the skasim-planner UI.

Drives the planner in headless system Chrome (Playwright), crops each shot to one
region of the UI and draws numbered callouts whose positions come from DOM bounding
boxes (elements are located by aria-label, role, data attributes or visible text).
Each image gets a legend, and a JSON sidecar ``[{n, label, selector}]`` lets the docs
refer to "(1) Phase centre". "Realization" comparisons place the same region under
different settings side by side.

Outputs ``docs/assets/screenshots/annotated/<name>.webp`` and ``<name>.json``.

Run with a Python that has ``playwright`` and ``pillow`` (e.g. a docs venv) and point
``--server-python`` at the project venv, or reuse a running planner with ``--url``::

    /path/to/docs-venv/bin/python scripts/docs_annotated_screenshots.py \\
        --port 8789 --server-python /path/to/project/.venv/bin/python
    /path/to/docs-venv/bin/python scripts/docs_annotated_screenshots.py \\
        --url http://127.0.0.1:8789 --only setup-time,compare-zoom

Every shot starts from a fresh browser context (default worked example, preview noise
seed 1), so the images are reproducible for a given commit.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import signal
import subprocess
import sys
import time
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import Browser, Locator, Page, sync_playwright

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = ROOT / "docs" / "assets" / "screenshots" / "annotated"
DEFAULT_CHROME = "/usr/bin/google-chrome"
VIEWPORT = {"width": 1600, "height": 1000}
DSF = 2  # device scale factor: crops are captured at 2 px per CSS px
MAX_W = 1400  # maximum output width (px)
MAX_H = 1500  # maximum height of the screenshot part of an image (px)
MAX_BYTES = 300_000

# Callout style: filled orange disc with a white ring and a white number.
ACCENT = (232, 89, 12)
ACCENT_DARK = (120, 40, 0)
R = 15  # badge radius (output px)
GAP = 12  # space between the screenshot and margin badges
BORDER = 18  # outer canvas border
SS = 3  # supersampling for anti-aliased overlay drawing
INK = (31, 41, 55)
MUTED = (100, 116, 139)
FRAME = (203, 213, 225)

FONT_DIRS = ("/usr/share/fonts/truetype/lato", "/usr/share/fonts/truetype/dejavu")
FONT_FILES = {
    "regular": ("Lato-Regular.ttf", "DejaVuSans.ttf"),
    "bold": ("Lato-Bold.ttf", "DejaVuSans-Bold.ttf"),
    "heavy": ("Lato-Heavy.ttf", "DejaVuSans-Bold.ttf"),
}


def font(size: int, weight: str = "regular") -> ImageFont.FreeTypeFont:
    for name in FONT_FILES[weight]:
        for d in FONT_DIRS:
            path = Path(d) / name
            if path.exists():
                return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size)


class ShotError(RuntimeError):
    pass


# --------------------------------------------------------------------------------------
# Callouts and layout
# --------------------------------------------------------------------------------------


@dataclass
class C:
    """One numbered callout.

    ``side`` places the badge in a margin outside the screenshot with a leader line
    ("left", "right", "top", "bottom") or next to / on the element without a leader
    ("l", "r", "t", "b" beside it; "tl", "tr", "bl", "br" on a corner; "c" centred).
    ``at`` turns the target into a point inside the element, in CSS px from its
    left/top edge (negative values count from the right/bottom edge); it is used
    for features drawn on a canvas (beam ellipse, compass, ...).
    """

    label: str
    sel: str
    side: str = "right"
    nth: int = 0
    at: tuple[float, float] | None = None
    size: tuple[float, float] | None = None  # with ``at``: a box of this size, not a point


@dataclass
class Resolved:
    n: int
    label: str
    selector: str
    side: str
    box: tuple[float, float, float, float]  # CSS px, viewport coordinates
    point: bool = False  # target is a point (``C.at``), marked with a ring


Box = tuple[float, float, float, float]


def element_box(page: Page, sel: str, nth: int = 0) -> Box:
    loc = page.locator(sel)
    count = loc.count()
    if count <= nth:
        raise ShotError(f"selector matched {count} element(s), need index {nth}: {sel!r}")
    b = loc.nth(nth).bounding_box()
    if not b or b["width"] <= 0 or b["height"] <= 0:
        raise ShotError(f"selector is not visible: {sel!r}")
    return (b["x"], b["y"], b["x"] + b["width"], b["y"] + b["height"])


def union(boxes: Sequence[Box]) -> Box:
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def resolve(page: Page, callouts: Sequence[C]) -> list[Resolved]:
    out = []
    for i, c in enumerate(callouts, start=1):
        x0, y0, x1, y1 = element_box(page, c.sel, c.nth)
        selector = c.sel if c.nth == 0 else f"{c.sel} >> nth={c.nth}"
        if c.at is not None:
            ax, ay = c.at
            px = x0 + ax if ax >= 0 else x1 + ax
            py = y0 + ay if ay >= 0 else y1 + ay
            w, h = c.size or (6.0, 6.0)
            x0, y0, x1, y1 = (
                (px, py, px + w, py + h) if c.size else (px - 3, py - 3, px + 3, py + 3)
            )
            selector = f"{selector} @ ({ax:g}, {ay:g}) px" + (
                f" size {w:g}x{h:g}" if c.size else ""
            )
        point = c.at is not None and c.size is None
        out.append(Resolved(i, c.label, selector, c.side, (x0, y0, x1, y1), point))
    return out


def spread(desired: list[float], lo: float, hi: float, gap: float) -> list[float]:
    """Move 1-D badge positions apart by at least ``gap`` while staying in [lo, hi]."""
    order = sorted(range(len(desired)), key=lambda i: desired[i])
    pos = [min(max(desired[i], lo), hi) for i in order]
    for k in range(1, len(pos)):
        pos[k] = max(pos[k], pos[k - 1] + gap)
    if pos and pos[-1] > hi:
        pos[-1] = hi
        for k in range(len(pos) - 2, -1, -1):
            pos[k] = min(pos[k], pos[k + 1] - gap)
    out = [0.0] * len(desired)
    for k, i in enumerate(order):
        out[i] = pos[k]
    return out


def wrap(text: str, fnt: ImageFont.FreeTypeFont, width: float) -> list[str]:
    lines: list[str] = []
    for para in text.split("\n"):
        words, cur = para.split(" "), ""
        for w in words:
            trial = f"{cur} {w}".strip()
            if fnt.getlength(trial) <= width or not cur:
                cur = trial
            else:
                lines.append(cur)
                cur = w
        lines.append(cur)
    return lines


def draw_badge(d: ImageDraw.ImageDraw, cx: float, cy: float, n: int, k: float = SS) -> None:
    r = R * k
    d.ellipse(
        (cx - r - 2.5 * k, cy - r - 2.5 * k, cx + r + 2.5 * k, cy + r + 2.5 * k),
        fill=(*ACCENT_DARK, 110),
    )
    d.ellipse(
        (cx - r - 2 * k, cy - r - 2 * k, cx + r + 2 * k, cy + r + 2 * k), fill=(255, 255, 255, 255)
    )
    d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(*ACCENT, 255))
    fnt = font(round((17 if n < 10 else 15) * k), "heavy")
    d.text((cx, cy + 0.5 * k), str(n), font=fnt, fill=(255, 255, 255, 255), anchor="mm")


RING = 9.0  # radius of the ring drawn around point targets (output px)


def draw_leader(
    d: ImageDraw.ImageDraw, a: tuple[float, float], b: tuple[float, float], ring: bool
) -> None:
    """Leader from badge edge ``a`` to target ``b``: a dot at an element, a ring at a point."""
    k = SS
    end = b
    if ring:  # stop at the ring so the feature inside stays visible
        dist = math.hypot(a[0] - b[0], a[1] - b[1]) or 1.0
        end = (b[0] + (a[0] - b[0]) * RING / dist, b[1] + (a[1] - b[1]) * RING / dist)
    line = (a[0] * k, a[1] * k, end[0] * k, end[1] * k)
    d.line(line, fill=(255, 255, 255, 230), width=round(5 * k))
    d.line(line, fill=(*ACCENT, 255), width=round(2.4 * k))
    cx, cy = b[0] * k, b[1] * k
    if ring:
        for rr, col, w in ((RING * k, (255, 255, 255, 235), 5.0), (RING * k, (*ACCENT, 255), 2.4)):
            d.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), outline=col, width=round(w * k))
        return
    rr = 3.4 * k
    d.ellipse((cx - rr - k, cy - rr - k, cx + rr + k, cy + rr + k), fill=(255, 255, 255, 240))
    d.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), fill=(*ACCENT, 255))


def legend_block(
    entries: Sequence[tuple[int, str]], width: int, cols: int = 1
) -> tuple[Image.Image, list[tuple[float, float, int]]]:
    """Render legend text (RGBA) and return badge centres to draw on the overlay."""
    fnt = font(19, "regular")
    line_h = 25
    col_w = (width - (cols - 1) * 24) / cols
    text_w = col_w - 2 * R - 14
    blocks = [(n, wrap(label, fnt, text_w)) for n, label in entries]
    per_col = math.ceil(len(blocks) / cols)
    columns = [blocks[i * per_col : (i + 1) * per_col] for i in range(cols)]

    def entry_h(lines: list[str]) -> float:
        return max(2 * R + 6, len(lines) * line_h + 6) + 6

    height = max(sum(entry_h(b[1]) for b in col) for col in columns if col) if blocks else 0
    img = Image.new("RGBA", (width, math.ceil(height)), (255, 255, 255, 0))
    d = ImageDraw.Draw(img)
    badges = []
    for ci, col in enumerate(columns):
        x = ci * (col_w + 24)
        y = 0.0
        for n, lines in col:
            h = entry_h(lines)
            badges.append((x + R + 2, y + R + 3, n))
            ty = y + R + 3 - (len(lines) * line_h) / 2 + line_h / 2 if len(lines) == 1 else y + 4
            for li, line in enumerate(lines):
                d.text(
                    (x + 2 * R + 14, ty + li * line_h),
                    line,
                    font=fnt,
                    fill=(*INK, 255),
                    anchor="lm" if len(lines) == 1 else "la",
                )
            y += h
    return img, badges


def annotate(
    shot: Image.Image,
    region: Box,
    items: Sequence[Resolved],
    *,
    legend: str = "auto",
    max_w: int = MAX_W,
) -> Image.Image:
    """Compose the cropped screenshot, callouts and legend into one image."""
    rx0, ry0, rx1, ry1 = region
    w_css, h_css = rx1 - rx0, ry1 - ry0
    margin = {s: any(it.side == s for it in items) for s in ("left", "right", "top", "bottom")}
    m = 2 * R + 2 * GAP
    ml, mr = (m if margin["left"] else 0), (m if margin["right"] else 0)
    mt, mb = (m if margin["top"] else 0), (m if margin["bottom"] else 0)
    if legend == "auto":
        legend = "right" if w_css / h_css < 1.25 and w_css < 700 else "bottom"
    legend_w = 380 if legend == "right" else 0
    avail = max_w - 2 * BORDER - ml - mr - (legend_w + 30 if legend_w else 0)
    s = min(float(DSF), avail / w_css, MAX_H / h_css)
    img = shot.resize((round(w_css * s), round(h_css * s)), Image.Resampling.LANCZOS)

    ox, oy = BORDER + ml, BORDER + mt
    content_w = ox + img.width + mr
    if legend == "right":
        lg, lg_badges = legend_block([(it.n, it.label) for it in items], legend_w)
        lx, ly = content_w + 30, oy
        canvas_w = lx + legend_w + BORDER
    else:
        canvas_w = max(content_w + BORDER, 760)
        cols = max(1, min(4, (canvas_w - 2 * BORDER) // 330))
        cols = min(cols, max(1, len(items)))
        lg, lg_badges = legend_block(
            [(it.n, it.label) for it in items], canvas_w - 2 * BORDER, cols
        )
        lx, ly = BORDER, oy + img.height + mb + 22
    canvas_h = max(oy + img.height + mb, (ly + lg.height) if items else 0) + BORDER
    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    canvas.paste(img, (ox, oy))
    d0 = ImageDraw.Draw(canvas)
    d0.rectangle((ox - 1, oy - 1, ox + img.width, oy + img.height), outline=FRAME, width=1)
    if legend == "bottom" and items:
        d0.line((BORDER, ly - 12, canvas_w - BORDER, ly - 12), fill=FRAME, width=1)

    def to_out(x: float, y: float) -> tuple[float, float]:
        return ox + (x - rx0) * s, oy + (y - ry0) * s

    overlay = Image.new("RGBA", (canvas_w * SS, canvas_h * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    boxes = {it.n: (*to_out(it.box[0], it.box[1]), *to_out(it.box[2], it.box[3])) for it in items}
    centres: dict[int, tuple[float, float]] = {}
    leaders: dict[int, tuple[tuple[float, float], tuple[float, float], bool]] = {}
    step = 2 * R + 7
    for side in ("left", "right", "top", "bottom"):
        group = [it for it in items if it.side == side]
        if not group:
            continue
        if side in ("left", "right"):
            ys = spread(
                [(boxes[it.n][1] + boxes[it.n][3]) / 2 for it in group],
                oy + R,
                oy + img.height - R,
                step,
            )
            bx = ox - GAP - R if side == "left" else ox + img.width + GAP + R
            for it, y in zip(group, ys, strict=True):
                x0, y0, x1, y1 = boxes[it.n]
                point = it.point
                ty = (y0 + y1) / 2 if point else min(max(y, y0 + 3), y1 - 3)
                tx = (x0 + x1) / 2 if point else (x0 - 5 if side == "left" else x1 + 5)
                centres[it.n] = (bx, y)
                start = (bx + R, y) if side == "left" else (bx - R, y)
                leaders[it.n] = (start, (tx, ty), point)
        else:
            xs = spread(
                [(boxes[it.n][0] + boxes[it.n][2]) / 2 for it in group],
                ox + R,
                ox + img.width - R,
                step,
            )
            by = oy - GAP - R if side == "top" else oy + img.height + GAP + R
            for it, x in zip(group, xs, strict=True):
                x0, y0, x1, y1 = boxes[it.n]
                point = it.point
                tx = (x0 + x1) / 2 if point else min(max(x, x0 + 3), x1 - 3)
                ty = (y0 + y1) / 2 if point else (y0 - 5 if side == "top" else y1 + 5)
                centres[it.n] = (x, by)
                start = (x, by + R) if side == "top" else (x, by - R)
                leaders[it.n] = (start, (tx, ty), point)
    for it in items:
        if it.n in centres:
            continue
        x0, y0, x1, y1 = boxes[it.n]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        pos = {
            "l": (x0 - R - 3, cy),
            "r": (x1 + R + 3, cy),
            "t": (cx, y0 - R - 3),
            "b": (cx, y1 + R + 3),
            "tl": (x0, y0),
            "tr": (x1, y0),
            "bl": (x0, y1),
            "br": (x1, y1),
            "c": (cx, cy),
        }.get(it.side)
        if pos is None:
            raise ShotError(f"unknown callout side {it.side!r}")
        centres[it.n] = (
            min(max(pos[0], R + 3), canvas_w - R - 3),
            min(max(pos[1], R + 3), canvas_h - R - 3),
        )
    for a, b, ring in leaders.values():
        draw_leader(d, a, b, ring)
    for n, (cx, cy) in centres.items():
        draw_badge(d, cx * SS, cy * SS, n)
    for bx, by, n in lg_badges:
        draw_badge(d, (lx + bx) * SS, (ly + by) * SS, n)
    overlay = overlay.resize((canvas_w, canvas_h), Image.Resampling.LANCZOS)
    canvas = canvas.convert("RGBA")
    canvas.alpha_composite(lg, (lx, ly))
    canvas.alpha_composite(overlay)
    return canvas.convert("RGB")


def compose_panels(
    panels: Sequence[tuple[str, str, Image.Image]], cols: int, max_w: int = MAX_W
) -> Image.Image:
    """Side-by-side realization panels, each headed by a numbered title and a subtitle."""
    gap = 22
    pw = math.floor((max_w - 2 * BORDER - (cols - 1) * gap) / cols)
    title_f, sub_f = font(22, "bold"), font(17, "regular")
    scaled = []
    for title, sub, im in panels:
        s = min(1.0, pw / im.width)
        scaled.append(
            (
                title,
                wrap(sub, sub_f, pw - 2 * R - 12),
                im.resize((round(im.width * s), round(im.height * s)), Image.Resampling.LANCZOS),
            )
        )
    head_h = 2 * R + 8 + max(len(sub) for _, sub, _ in scaled) * 22 + 8
    rows = math.ceil(len(scaled) / cols)
    row_h = [
        head_h + max(im.height for _, _, im in scaled[r * cols : (r + 1) * cols])
        for r in range(rows)
    ]
    width = 2 * BORDER + cols * pw + (cols - 1) * gap
    height = 2 * BORDER + sum(row_h) + (rows - 1) * gap
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    overlay = Image.new("RGBA", (width * SS, height * SS), (0, 0, 0, 0))
    d, do = ImageDraw.Draw(canvas), ImageDraw.Draw(overlay)
    for i, (title, sub, im) in enumerate(scaled):
        r, c = divmod(i, cols)
        x = BORDER + c * (pw + gap)
        y = BORDER + sum(row_h[:r]) + r * gap
        draw_badge(do, (x + R + 3) * SS, (y + R + 3) * SS, i + 1)
        d.text((x + 2 * R + 14, y + R + 3), title, font=title_f, fill=INK, anchor="lm")
        for li, line in enumerate(sub):
            d.text((x + 2 * R + 14, y + 2 * R + 10 + li * 22), line, font=sub_f, fill=MUTED)
        px = x + (pw - im.width) // 2
        canvas.paste(im, (px, y + head_h))
        d.rectangle(
            (px - 1, y + head_h - 1, px + im.width, y + head_h + im.height), outline=FRAME, width=1
        )
    overlay = overlay.resize((width, height), Image.Resampling.LANCZOS)
    out = canvas.convert("RGBA")
    out.alpha_composite(overlay)
    return out.convert("RGB")


def save_webp(img: Image.Image, path: Path) -> int:
    for quality in (90, 86, 82, 78, 74, 70, 64, 58, 50):
        buf = io.BytesIO()
        img.save(buf, format="WEBP", quality=quality, method=6)
        if buf.tell() <= MAX_BYTES:
            break
    else:
        scale = math.sqrt(MAX_BYTES / buf.tell()) * 0.95
        img = img.resize(
            (round(img.width * scale), round(img.height * scale)), Image.Resampling.LANCZOS
        )
        buf = io.BytesIO()
        img.save(buf, format="WEBP", quality=70, method=6)
    path.write_bytes(buf.getvalue())
    return buf.tell()


# --------------------------------------------------------------------------------------
# Browser helpers
# --------------------------------------------------------------------------------------


IDLE_JS = """() => {
    const dot = document.querySelector('.sync-dot');
    if (!dot || dot.classList.contains('busy')) return false;
    if (document.querySelector('.busy-pill')) return false;
    const text = document.body.innerText || '';
    return !text.includes('Updating preview') && !text.includes('computing…');
}"""


def wait_idle(
    page: Page, pre_ms: int = 450, extra_ms: int = 500, timeout_ms: int = 120_000
) -> None:
    page.wait_for_timeout(pre_ms)
    page.wait_for_function(IDLE_JS, timeout=timeout_ms)
    page.wait_for_timeout(extra_ms)
    banner = page.locator(".error-banner")
    if banner.count():
        raise ShotError(f"error banner: {banner.first.inner_text()}")


def load_hi_example(page) -> None:
    """Switch a fresh page to Quick setup "MID AA* HI" (the multi-pass HI worked example)."""
    page.locator('[aria-label="Quick setup"]').select_option("mid_hi")
    wait_idle(page, pre_ms=600, extra_ms=600)


def section(page: Page, name: str, want_open: bool = True) -> Locator:
    sec = page.locator(f'section[data-section="{name}"]')
    head = sec.locator("button.section-head")
    if (head.get_attribute("aria-expanded") == "true") != want_open:
        head.click()
        page.wait_for_timeout(200)
    return sec


SECTIONS = ("telescope", "observation", "time", "models", "imaging", "noise", "effects")


def only_section(page: Page, name: str) -> Locator:
    """Collapse every setup section except ``name`` and scroll it to the panel top."""
    for other in SECTIONS:
        if other != name:
            section(page, other, False)
    sec = section(page, name, True)
    sec.evaluate("el => el.scrollIntoView({block: 'start'})")
    page.wait_for_timeout(250)
    return sec


def set_range(loc: Locator, value: float) -> None:
    loc.evaluate(
        """(el, v) => {
            const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;
            setter.call(el, String(v));
            el.dispatchEvent(new Event('input', {bubbles: true}));
            el.dispatchEvent(new Event('change', {bubbles: true}));
        }""",
        value,
    )


def set_number(loc: Locator, value: str) -> None:
    loc.fill(value)
    loc.press("Enter")


def ensure_tall(page: Page, loc: Locator, extra: int = 40) -> None:
    """Grow the viewport height when a region does not fit (tall setup sections)."""
    box = loc.bounding_box()
    if box and box["y"] + box["height"] + extra > page.viewport_size["height"]:
        page.set_viewport_size(
            {"width": VIEWPORT["width"], "height": math.ceil(box["y"] + box["height"] + extra)}
        )
        page.wait_for_timeout(400)
        loc.evaluate("el => el.scrollIntoView({block: 'start'})")
        page.wait_for_timeout(300)


def rail(page: Page, want_open: bool) -> None:
    btn = page.locator('[aria-label="Toggle results column"]')
    if (btn.get_attribute("aria-pressed") == "true") != want_open:
        btn.click()
        page.wait_for_timeout(500)


def display_panel(page: Page, want_open: bool) -> None:
    open_now = page.locator(".sky-inspector").count() > 0
    if open_now != want_open:
        page.locator(".sky-toolbar button:has-text('Display')").click()
        page.wait_for_timeout(500)


def zoom_value(page: Page) -> float:
    text = page.locator(".zoom-readout").inner_text().strip().rstrip("×")
    return float(text)


def set_zoom(page: Page, target: float) -> None:
    for _ in range(12):
        z = zoom_value(page)
        if math.isclose(z, target, rel_tol=1e-3):
            return
        label = "Zoom in" if z < target else "Zoom out"
        page.locator(f'.zoom-hud [aria-label="{label}"]').click()
        wait_idle(page, pre_ms=350, extra_ms=300)
    raise ShotError(f"could not reach zoom {target} (at {zoom_value(page)})")


def preview_options(page: Page, *, size: str = "512", pb_cutoff: str | None = None) -> None:
    display_panel(page, True)
    page.locator('[aria-label="Preview resolution"]').select_option(size)
    if pb_cutoff is not None:
        page.locator('[aria-label="PB cutoff"]').select_option(pb_cutoff)
    display_panel(page, False)
    wait_idle(page)


def product(page: Page, name: str) -> None:
    page.locator(f'[aria-label="Image product"] button:text-is("{name}")').click()
    wait_idle(page)


def pb_corrected(page: Page, want: bool) -> None:
    btn = page.locator('[aria-label="PB-corrected view"]')
    cls = btn.get_attribute("class") or ""
    pressed = btn.get_attribute("aria-pressed")
    on = pressed == "true" if pressed is not None else ("active" in cls or "is-on" in cls)
    if on != want:
        btn.click()
        wait_idle(page)


# --------------------------------------------------------------------------------------
# Shot runner
# --------------------------------------------------------------------------------------


@dataclass
class Shot:
    name: str
    title: str
    page: str  # docs page it best illustrates
    section: str  # heading on that page
    func: Callable[[Runner, Shot], None]


class Runner:
    def __init__(self, browser: Browser, url: str, out_dir: Path) -> None:
        self.browser = browser
        self.url = url
        self.out_dir = out_dir
        self.records: dict[str, dict] = {}
        self.meta: dict = {}
        self.bg_resp: dict = {}
        self._ctx = None

    def fresh(self, height: int | None = None) -> Page:
        if self._ctx is not None:
            self._ctx.close()
        vp = dict(VIEWPORT)
        if height:
            vp["height"] = height
        self._ctx = self.browser.new_context(
            viewport=vp, device_scale_factor=DSF, color_scheme="light", reduced_motion="reduce"
        )
        page = self._ctx.new_page()
        page.set_default_timeout(60_000)
        self.meta = {}
        self.bg_resp = {}
        page.on("response", self._on_response)
        page.goto(self.url, wait_until="networkidle")
        page.wait_for_selector(".sky-overlay-canvas", timeout=90_000)
        wait_idle(page, pre_ms=800, extra_ms=800)
        return page

    def _on_response(self, resp) -> None:
        """Keep the metadata of the latest sky preview and background generation."""
        if resp.ok and resp.url.endswith("/api/preview"):
            raw = resp.headers.get("x-preview-meta")
            if raw:
                self.meta = json.loads(raw)
        elif resp.ok and resp.url.endswith("/api/models/background"):
            try:
                self.bg_resp = resp.json()
            except Exception:  # noqa: BLE001
                pass

    def close(self) -> None:
        if self._ctx is not None:
            self._ctx.close()
            self._ctx = None

    @staticmethod
    def grab(page: Page) -> Image.Image:
        raw = page.screenshot(type="png", animations="disabled", caret="hide")
        return Image.open(io.BytesIO(raw)).convert("RGB")

    @staticmethod
    def crop(img: Image.Image, page: Page, region: Box) -> tuple[Image.Image, Box]:
        vw, vh = page.viewport_size["width"], page.viewport_size["height"]
        x0, y0 = max(0.0, region[0]), max(0.0, region[1])
        x1, y1 = min(float(vw), region[2]), min(float(vh), region[3])
        box = (x0, y0, x1, y1)
        return img.crop(tuple(round(v * DSF) for v in box)), box

    def region(self, page: Page, sels: str | Sequence[str], pad: float | Box = 10) -> Box:
        sels = [sels] if isinstance(sels, str) else list(sels)
        b = union([element_box(page, s) for s in sels])
        p = (pad, pad, pad, pad) if isinstance(pad, (int, float)) else pad
        return (b[0] - p[0], b[1] - p[1], b[2] + p[2], b[3] + p[3])

    def annotated(
        self,
        shot: Shot,
        page: Page,
        region: Box,
        callouts: Sequence[C],
        *,
        legend: str = "auto",
        hover: tuple[float, float] | None = None,
    ) -> None:
        items = resolve(page, callouts)
        if hover is not None:
            page.mouse.move(*hover)
            page.wait_for_timeout(500)
        img, box = self.crop(self.grab(page), page, region)
        out = annotate(img, box, items, legend=legend)
        self._write(
            shot, out, [{"n": it.n, "label": it.label, "selector": it.selector} for it in items]
        )

    def panels(
        self,
        shot: Shot,
        panels: Sequence[tuple[str, str, Image.Image, str, str]],
        cols: int,
    ) -> None:
        out = compose_panels([(t, s, im) for t, s, im, _, _ in panels], cols)
        meta = [
            {"n": i, "label": t, "selector": sel, "state": state}
            for i, (t, _, _, sel, state) in enumerate(panels, start=1)
        ]
        self._write(shot, out, meta)

    def snap(self, page: Page, sel: str, pad: float | Box = 8) -> Image.Image:
        img, _ = self.crop(self.grab(page), page, self.region(page, sel, pad))
        return img

    def _write(self, shot: Shot, img: Image.Image, meta: list[dict]) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        size = save_webp(img, self.out_dir / f"{shot.name}.webp")
        (self.out_dir / f"{shot.name}.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False) + "\n"
        )
        self.records[shot.name] = {"size": size, "w": img.width, "h": img.height, "items": meta}
        print(
            f"  {shot.name}.webp  {img.width}x{img.height}  {size / 1024:.0f} KiB  "
            f"{len(meta)} labels",
            flush=True,
        )


# --------------------------------------------------------------------------------------
# Shots: header and menus
# --------------------------------------------------------------------------------------

HEADER = "header.app-header"


def shot_header(r: Runner, shot: Shot) -> None:
    page = r.fresh()
    callouts = [
        C("Plan title (click to edit)", '[aria-label="Observation plan title"]', "bottom"),
        C(
            "Workspace tabs: Sky, Spectrum, Array & PSF, Beam & track, Config (keys 1–5)",
            '[role="tablist"][aria-label="Workspace views"]',
            "bottom",
        ),
        C("Sync status: estimates and preview up to date", ".sync-dot", "bottom"),
        C("Checks chip: count of warnings and errors", ".checks-chip", "bottom"),
        C("Reset plan to the worked example", '[aria-label="Reset plan"]', "bottom"),
        C("Export menu", f'{HEADER} button.btn-primary:has-text("Export")', "bottom"),
        C("Help: provenance legend and shortcuts", '[aria-label="Help"]', "bottom"),
        C("Light / dark theme", '[aria-label="Toggle theme"]', "bottom"),
        C("Show / hide the Results column", '[aria-label="Toggle results column"]', "bottom"),
    ]
    r.annotated(shot, page, r.region(page, HEADER, (0, 0, 0, 2)), callouts)


def shot_menu_export(r: Runner, shot: Shot) -> None:
    page = r.fresh()
    page.locator(f'{HEADER} button.btn-primary:has-text("Export")').click()
    page.wait_for_timeout(400)
    pop = ".popover-export"

    def item(text: str) -> str:
        return f'{pop} .menu-item:has-text("{text}")'

    button = f'{HEADER} button.btn-primary:has-text("Export")'
    callouts = [
        C("Export button (opens this menu)", button, "top"),
        C("Run bundle (.zip): SKASim config plus every sky-model file", item("Run bundle")),
        C("Config only (.json): the SKASim input file", item("Config only")),
        C(
            "WSClean commands (.sh): the WSClean call SKASim makes for each pass",
            item("WSClean commands"),
        ),
        C("Observation summary (.md): readable report", item("Observation summary (.md)")),
        C(
            "Observation summary (.json): machine-readable report",
            item("Observation summary (.json)"),
        ),
        C("Save session (.json): reopen this plan in the planner later", item("Save session")),
        C("Open…: load a planner session or a SKASim config", item("Open…")),
    ]
    region = r.region(page, [pop, button], (8, 6, 6, 8))
    r.annotated(shot, page, region, callouts, legend="right")


def shot_menu_help(r: Runner, shot: Shot) -> None:
    page = r.fresh()
    page.locator('[aria-label="Help"]').click()
    page.wait_for_timeout(400)
    pop = f"{HEADER} .popover:has-text('Provenance legend')"
    callouts = [
        C(
            "SKASim rule (exact): value follows SKASim's own rules",
            f"{pop} .kv-row:has-text('SKASim rule')",
            "left",
        ),
        C(
            "Planner estimate: analytical or Fourier estimate",
            f"{pop} .kv-row:has-text('Planner estimate')",
            "left",
        ),
        C(
            "Placeholder data: bundled stand-in values",
            f"{pop} .kv-row:has-text('Placeholder')",
            "left",
        ),
        C(
            "Full simulation needed: only SKASim can answer",
            f"{pop} .kv-row:has-text('Full simulation')",
            "left",
        ),
        C(
            "Show provenance as text labels instead of dots",
            f"{pop} label:has-text('Show provenance as text labels')",
            "left",
        ),
        C("Keyboard shortcuts", f"{pop} code >> nth=0", "left"),
    ]
    region = r.region(page, [pop, '[aria-label="Help"]'], (60, 8, 12, 12))
    r.annotated(shot, page, region, callouts, legend="right")


def shot_menu_quick_setup(r: Runner, shot: Shot) -> None:
    page = r.fresh()
    # A native <select> pop-up is not part of a screenshot: float a list-box copy of the
    # options under the closed menu, where the pop-up would open.
    page.locator('[aria-label="Quick setup"]').evaluate(
        """el => {
            const r = el.getBoundingClientRect();
            const c = el.cloneNode(true);
            c.options[0].remove();
            c.size = c.options.length;
            c.selectedIndex = -1;
            c.setAttribute('aria-label', 'Quick setup options');
            Object.assign(c.style, {position: 'fixed', left: r.left + 'px',
                top: r.bottom + 4 + 'px', width: r.width + 40 + 'px', height: 'auto',
                zIndex: 1000, padding: '4px',
                background: '#fff', boxShadow: '0 8px 24px rgba(15, 23, 42, 0.18)'});
            document.body.appendChild(c);
        }"""
    )
    page.wait_for_timeout(300)
    opts = '[aria-label="Quick setup options"]'
    descr = {
        "MID AA* HI": "SKA-MID AA* HI spectral-line setup",
        "MID AA2 continuum": "SKA-MID AA2 continuum setup",
        "LOW AA* full band": "SKA-LOW AA* full-band continuum setup",
        "MeerKAT L-band continuum": "MeerKAT L-band continuum setup",
        "VLA-A L-band continuum": "VLA A-configuration L-band continuum setup",
    }
    callouts = [
        C(
            "Quick setup menu: replaces the plan with a starter setup",
            '[aria-label="Quick setup"]',
            "left",
        ),
        C(
            "Expand / collapse every setup section",
            '.quick-setups-bar button:has-text("Expand all")',
        ),
    ]
    for text in (t.strip() for t in page.locator(f"{opts} option").all_inner_texts()):
        if text in descr:
            callouts.append(C(descr[text], f'{opts} option:text-is("{text}")'))
    region = r.region(page, [".quick-setups-bar", opts], (8, 8, 0, 12))
    r.annotated(shot, page, region, callouts, legend="right")


# --------------------------------------------------------------------------------------
# Shots: setup panel sections
# --------------------------------------------------------------------------------------


def row(sec: str, label: str) -> str:
    return f'section[data-section="{sec}"] .field-inline:has(.fi-label:text-is("{label}"))'


def head(sec: str) -> str:
    return f'section[data-section="{sec}"] button.section-head'


def section_shot(r: Runner, shot: Shot, page: Page, name: str, callouts: Sequence[C]) -> None:
    loc = only_section(page, name)
    ensure_tall(page, loc)
    wait_idle(page, pre_ms=200, extra_ms=300)
    r.annotated(
        shot,
        page,
        r.region(page, f'section[data-section="{name}"]', (4, 2, 0, 1)),
        callouts,
        legend="right",
    )


def shot_setup_telescope(r: Runner, shot: Shot) -> None:
    page = r.fresh()
    s = 'section[data-section="telescope"]'
    callouts = [
        C("Section header: summary of the array (click to fold)", head("telescope")),
        C(
            "Observatory buttons (SKA-MID, SKA-LOW, MeerKAT, ...)",
            f'{s} button.chip:text-is("VLA")',
        ),
        C("Other observatories known to SKASim", '[aria-label="Other observatories"]'),
        C(
            "Assembly / configuration: stations and maximum baseline",
            f'{s} select[data-field="telescope"]',
        ),
    ]
    section_shot(r, shot, page, "telescope", callouts)


def shot_setup_spectral(r: Runner, shot: Shot) -> None:
    page = r.fresh()
    s = 'section[data-section="observation"]'
    grid = row("observation", "BW · N ch")
    callouts = [
        C("Spectral mode: Continuum, Zoom or Line", f'{s} .seg:has(button:text-is("Zoom"))'),
        C("Receiver band", row("observation", "Band")),
        C("Receiver range of the selected band", f"{s} >> text=/receiver:/"),
        C("Centre frequency", '[aria-label="Centre frequency in MHz"]'),
        C("Which grid quantities you type in", '[aria-label="Spectral grid inputs"]'),
        C("Bandwidth and channel count", f"{grid} .pair"),
        C("Derived channel width", f"{grid} output.derived-value"),
    ]
    section_shot(r, shot, page, "observation", callouts)


def shot_setup_time(r: Runner, shot: Shot) -> None:
    page = r.fresh()
    s = 'section[data-section="time"]'
    callouts = [
        C("Observation duration and unit", '[aria-label="Observation duration unit"]'),
        C(
            "Duration slider (log scale, 1 min – 12 h)",
            '[aria-label^="Observation duration (log scale"]',
        ),
        C("Correlator dump time τ", '[aria-label^="Correlator integration dump"]', "l"),
        C("Dump-time presets (s)", f'{s} .seg:has(button:text-is("½"))'),
        C("Number of dumps and PB-edge time-smearing retention", f"{s} >> text=/dumps ·/"),
        C("Target rms for the time solver", '[aria-label="Target rms in µJy per beam"]', "l"),
        C(
            "Which rms the target refers to: Auto, Continuum or Per channel",
            f"{row('time', 'Time for rms')} select",
            "b",
        ),
        C("Solve: set the duration that reaches the target rms", f'{s} button:text-is("Solve")'),
    ]
    section_shot(r, shot, page, "time", callouts)


def shot_setup_models(r: Runner, shot: Shot) -> None:
    page = r.fresh()
    s = 'section[data-section="models"]'
    only_section(page, "models")
    # Move the third demo model (HI disc galaxy) so the "moved" badge is visible on the bottom row.
    page.locator(f'{s} button[aria-label^="Move "]').nth(2).click()
    page.evaluate("() => document.activeElement && document.activeElement.blur()")
    page.mouse.move(2, 2)
    wait_idle(page, pre_ms=500, extra_ms=500)
    callouts = [
        C("Phase centre (RA / Dec)", '[aria-label="Phase centre (RA / Dec)"]'),
        C("Drop zone: upload FITS images, cubes or catalogues", f"{s} .dropzone"),
        C("Read a model from a path on the server disk", f'{s} button:text-is("Add")'),
        C(
            "Demo field: Add demo field at the current phase centre",
            f'{s} button:has-text("Add demo field")',
        ),
        C(
            "Background field diameter (% PB or degrees)",
            '[aria-label="Background field diameter"]',
        ),
        C("Background source density", '[aria-label="Background source density"]'),
        C(
            "Seed and Add background sources",
            f'{s} .inline-fields:has([aria-label="Background realization seed"])',
        ),
        C(
            "Include extended radio galaxies (FR I, FR II, bent tails)",
            f'{s} label:has-text("Include extended radio galaxies")',
        ),
        C("Footprint colour in the sky viewer", f"{s} .color-swatch", "bottom", nth=2),
        C("Show / hide the model", f'{s} .model-row input[type="checkbox"]', "bottom", nth=2),
        C("Model name: click for details", f"{s} button.model-name", "bottom", nth=2),
        C(
            "Moved badge: click to restore the original position",
            f"{s} button.model-moved-tag",
            "bottom",
        ),
        C(
            "Centre the phase centre on this model",
            f'{s} button[aria-label^="Fix phase centre to"]',
            "bottom",
            nth=2,
        ),
        C(
            "Centre on this model and fit the FoV to it",
            f'{s} button[aria-label^="Fix phase centre & FoV"]',
            "bottom",
            nth=2,
        ),
        C(
            "Move model to phase centre (in memory, files untouched)",
            f'{s} button[aria-label^="Move "]',
            "bottom",
            nth=2,
        ),
        C("Remove the model", f'{s} button[title="Remove model"]', "bottom", nth=2),
    ]
    section_shot(r, shot, page, "models", callouts)


def shot_setup_imaging(r: Runner, shot: Shot) -> None:
    page = r.fresh()
    load_hi_example(page)
    s = 'section[data-section="imaging"]'
    callouts = [
        C("Imaging passes: select a pass", f'{s} button.chip:text-is("cont")', "left"),
        C("Add (+) or remove (−) a pass", f'{s} button.chip:has-text("Remove")'),
        C("Imager: WSClean or OSKAR dirty", row("imaging", "Imager")),
        C("Mode: Auto, Continuum (MFS) or Cube", row("imaging", "Mode")),
        C("Geometry inputs (FoV, pixels, cell)", '[aria-label="Image geometry inputs"]'),
        C("Field of view and image size", row("imaging", "FoV · pixels")),
        C(
            "Suggest FoV (primary beam) and cell (PSF / 5)",
            '[role="group"][aria-label="Auto-fill image geometry"]',
        ),
        C("Briggs robust weighting", row("imaging", "Briggs robust")),
        C("uv range (-minuv-l / -maxuv-l)", row("imaging", "uv range")),
        C("Additional WSClean parameters", f"{s} details summary"),
        C("Extra WSClean flags, two-way synced", f"{s} textarea.wsclean-flags-box"),
    ]
    section_shot(r, shot, page, "imaging", callouts)


def shot_setup_noise(r: Runner, shot: Shot) -> None:
    page = r.fresh()
    s = 'section[data-section="noise"]'
    callouts = [
        C("Thermal-noise mode", '[aria-label="Thermal noise mode"]'),
        C("SEFD file used by SKASim", '[aria-label="SEFD file"]'),
        C("Generate and download the SEFD table", f'{s} button:has-text("SEFD JSON")'),
        C("Correlator efficiency ηc", '[aria-label="Correlator efficiency"]'),
        C("Gridding kernel of the preview engine", '[aria-label="Gridding kernel"]'),
        C("Dump sampling: Exact uses every dump", row("noise", "Dump sampling")),
    ]
    section_shot(r, shot, page, "noise", callouts)


def shot_setup_effects(r: Runner, shot: Shot) -> None:
    page = r.fresh()
    sec = only_section(page, "effects")
    for name in ("Realistic smearing", "CLEAN residuals", "Calibration errors"):
        sec.locator(f'.switch-row:has-text("{name}") input[role="switch"]').check()
        wait_idle(page, pre_ms=500, extra_ms=500)
    s = 'section[data-section="effects"]'

    def sw(name: str) -> str:
        return f'{s} .switch-row:has-text("{name}") input[role="switch"]'

    callouts = [
        C("Scope: affects the sky preview and FITS exports only", f"{s} .effect-scope"),
        C("Primary-beam model", '[aria-label="Primary beam model"]'),
        C("Realistic bandwidth and time smearing", sw("Realistic smearing")),
        C("CLEAN residuals in the Restored image", sw("CLEAN residuals")),
        C("Calibration errors", sw("Calibration errors")),
        C("Calibration quality presets", '[aria-label="Calibration quality"]'),
        C("Per-antenna gain rms: amplitude (%) and phase (°)", row("effects", "Gain rms")),
        C("Solution interval and presets", row("effects", "Solution interval")),
        C("Seed of the gain errors", '[aria-label="Calibration seed"]'),
        C("Summary of each effect on the current preview", f"{s} .effect-summary >> nth=-1"),
    ]
    section_shot(r, shot, page, "effects", callouts)


# --------------------------------------------------------------------------------------
# Shots: sky viewer, display panel, results
# --------------------------------------------------------------------------------------

CANVAS = ".sky-overlay-canvas"


def shot_sky_toolbar(r: Runner, shot: Shot) -> None:
    page = r.fresh()
    load_hi_example(page)
    t = ".sky-toolbar"
    callouts = [
        C("Imaging pass shown", f'{t} [aria-label="Imaging pass"]', "top"),
        C(
            "Image product: Restored, Dirty, Model × PB, Model",
            f'{t} [aria-label="Image product"]',
            "top",
        ),
        C("PB corrected: divide by the primary beam", '[aria-label="PB-corrected view"]', "top"),
        C("Continuum image or a single channel", f'{t} [aria-label="Spectral selection"]', "top"),
        C("Go to model: centre and zoom on a sky model", '[aria-label="Centre on model"]', "top"),
        C(
            "Display panel: colour scale, overlays, export",
            f"{t} button:has-text('Display')",
            "top",
        ),
    ]
    r.annotated(shot, page, r.region(page, t, (4, 4, 4, 4)), callouts, legend="bottom")


def shot_sky_viewer(r: Runner, shot: Shot) -> None:
    page = r.fresh()
    rail(page, False)
    wait_idle(page)
    cbox = element_box(page, CANVAS)
    w, h = cbox[2] - cbox[0], cbox[3] - cbox[1]
    # Pick a point on the 50 % primary-beam contour near the upper-left edge,
    # below the image label. The view is centred on the phase centre at 1x.
    radius = r.meta["pb_fwhm_deg"] / 2 / r.meta["fov_deg"] * w
    pb_x = 6.0
    pb_y = h / 2 - math.sqrt(radius**2 - (w / 2 - pb_x) ** 2)
    # Canvas overlays are placed with the constants of SkyPreviewTab.tsx (compass at
    # (W-26, 34), beam ellipse at (30, H-30), scale bar from x = 52 at H-16).
    callouts = [
        C("Image label: pass and Stokes parameter", CANVAS, "top", at=(6, 3), size=(76, 16)),
        C("Primary-beam contour (50 % = FWHM)", CANVAS, "left", at=(pb_x, pb_y)),
        C("Pixel-averaged badge: click to zoom to full resolution", ".sky-badge", "top"),
        C("N / E compass", CANVAS, "top", at=(-60, 5), size=(42, 34)),
        C("Synthesised beam (PSF ellipse)", CANVAS, "left", at=(30, -30)),
        C("Scale bar", CANVAS, "bottom", at=(52, -26), size=(60, 14)),
        C(
            "Zoom controls: out, level, in, fit, recentre",
            '[role="group"][aria-label="Zoom"]',
            "bottom",
        ),
        C("Colour bar in flux and σ units; drag to change the maximum", ".cbar-wrap", "right"),
        C("Offset axes from the phase centre", ".sky-axis-corner", "left"),
        C(
            "Cursor read-out: position, offset, flux, S/N, PB response",
            ".sky-readout-cursor",
            "bottom",
        ),
        C("Cell size and noise of the displayed and full images", ".sky-readout-stats", "bottom"),
    ]
    hover = ((cbox[0] + cbox[2]) / 2 + 40, (cbox[1] + cbox[3]) / 2 - 30)
    region = r.region(page, [".sky-plot-group", ".sky-readout"], (10, 14, 10, 6))
    r.annotated(shot, page, region, callouts, legend="bottom", hover=hover)


def open_docked_inspector(page: Page) -> None:
    rail(page, False)
    display_panel(page, True)
    wait_idle(page)


def shot_sky_display_colour(r: Runner, shot: Shot) -> None:
    page = r.fresh()
    open_docked_inspector(page)
    insp = ".sky-inspector"
    sec = f"{insp} .insp-section:has(h3:text-is('Colour scale'))"
    callouts = [
        C("Colour map", '[aria-label="Colour map"]', "left"),
        C("Stretch: asinh (noise-anchored), sqrt, linear", '[aria-label="Display stretch"]'),
        C(
            "Scale presets: Auto, Faint, clip percentiles, Min–Max",
            '[aria-label="Scale clip preset"]',
            "left",
        ),
        C(
            "Noise reference σ: full-resolution image or displayed pixels",
            f"{sec} .sky-sigma-ref-label",
            "left",
        ),
        C("Reference σ value", f"{sec} .sky-sigma-ref .sky-side-meta"),
        C("Minimum and maximum of the colour scale", '[aria-label="Minimum display flux"]', "left"),
        C("Flux unit", '[aria-label="Display flux unit"]'),
        C("Lock scale across zooms, views and edits", f"{sec} .switch-row:has-text('Lock scale')"),
    ]
    r.annotated(shot, page, r.region(page, sec, (6, 6, 6, 6)), callouts, legend="right")


def shot_sky_display_overlays(r: Runner, shot: Shot) -> None:
    page = r.fresh()
    open_docked_inspector(page)
    insp = ".sky-inspector"
    ov = f"{insp} .insp-section:has(h3:text-is('Overlays'))"
    pe = f"{insp} .insp-section:has(h3:text-is('Preview & export'))"
    chips = '[role="group"][aria-label="Sky overlays"]'
    callouts = [
        C("PB: primary-beam 50 % and cutoff contours", f'{chips} button:text-is("PB")', "left"),
        C(
            "FoV: active imaging-pass field",
            f'{chips} button:text-is("FoV")',
            "top",
            at=(-12, 0),
            size=(12, 12),
        ),
        C("Footprints of the sky models", f'{chips} button:text-is("Footprints")', "top"),
        C("Beam: PSF ellipse, scale bar and compass", f'{chips} button:text-is("Beam")'),
        C("σ contours", f'{chips} button:has-text("contours")', "left"),
        C("PB cutoff of the PB-corrected view", '[aria-label="PB cutoff"]'),
        C(
            "Contour levels: list of σ levels or √N steps",
            f'{ov} [aria-label="Contour levels"] >> nth=0',
            "left",
        ),
        C("Negative contours (dashed)", f"{ov} .switch-row:has-text('Negative')"),
        C(
            "Contour level chips (click × to remove)",
            f'{ov} [aria-label^="Remove "] >> nth=0 >> xpath=..',
            "left",
        ),
        C("Add σ levels", '[aria-label="Add contour sigma level"]', "left"),
        C("Contour colour", '[aria-label="Contour colour"]', "left"),
        C("Preview grid size", '[aria-label="Preview resolution"] >> xpath=..', "left"),
        C("New thermal-noise realization", f'{pe} button[title^="Generate a new"]'),
        C("Download the displayed image (PNG)", f'{pe} button:has-text("PNG")', "left"),
        C("Download a FITS image", f'{pe} button:has-text("FITS")'),
    ]
    r.annotated(shot, page, r.region(page, [ov, pe], (6, 6, 6, 6)), callouts, legend="right")


def shot_results_rail(r: Runner, shot: Shot) -> None:
    page = r.fresh()
    load_hi_example(page)
    rl = ".results-rail"
    callouts = [
        C("Imaging pass the results refer to", f'{rl} [aria-label="Imaging pass"]', "right"),
        C("Plan summary: array, frequency, time, target, image", f"{rl} .rail-plan", "left"),
        C("Headline sensitivity: image rms with weighting", f"{rl} .rail-hero", "left"),
        C("Natural-weight rms × weighting penalty", f"{rl} .rail-hero-sub", "left"),
        C("Result tiles (hover for definitions)", f"{rl} .rail-tile >> nth=0", "left"),
        C(
            "Provenance dot: estimate, SKASim rule or placeholder",
            f"{rl} .rail-tile .prov-dot >> nth=1",
            "l",
        ),
        C("Checks filter by severity", f'{rl} [aria-label="Filter checks by severity"]', "left"),
        C("A check: click to jump to the setting", f"{rl} .check-row >> nth=0", "left"),
    ]
    region = r.region(page, rl, (4, 4, 4, 0))
    region = (region[0], region[1], region[2], element_box(page, f"{rl} .check-row >> nth=1")[3])
    r.annotated(shot, page, region, callouts, legend="right")


def shot_results_band(r: Runner, shot: Shot) -> None:
    page = r.fresh()
    rail(page, False)
    wait_idle(page)
    b = ".results-band"
    callouts = [
        C("Array and plan summary", f"{b} .band-plan", "bottom"),
        C("Headline continuum rms", f"{b} .band-item.band-hero", "bottom"),
        C(
            "Further results: channel rms, ΔTb, PSF, PB FWHM, LAS, ...",
            f"{b} .band-item >> nth=3",
            "bottom",
        ),
    ]
    r.annotated(shot, page, r.region(page, b, (4, 4, 4, 4)), callouts, legend="bottom")


# --------------------------------------------------------------------------------------
# Shots: workspace tabs
# --------------------------------------------------------------------------------------


def tab(page: Page, name: str) -> None:
    page.locator(f'[role="tab"]:has-text("{name}")').click()
    wait_idle(page, pre_ms=600, extra_ms=800)


def tab_region(page: Page) -> Box:
    """The workspace, cut just below its last plot card."""
    x0, y0, x1, _ = element_box(page, ".workspace")
    return (x0, y0, x1, element_box(page, ".workspace .plot-card >> nth=-1")[3] + 14)


def card(title: str, exact: bool = False) -> str:
    if exact:
        return f'.workspace .plot-card:has(.plot-card-head > span:first-child:text-is("{title}"))'
    return f'.workspace .plot-card:has(.plot-card-head:has-text("{title}"))'


def shot_tab_array(r: Runner, shot: Shot) -> None:
    page = r.fresh(height=1300)  # the four plot cards fit without scrolling
    tab(page, "Array & PSF")
    w = ".workspace"
    callouts = [
        C("Briggs robust of the active pass", f'{w} [aria-label="Briggs robust"]', "t"),
        C("uv range cut", f'{w} [aria-label="Maximum uv distance (-maxuv-l)"]', "r"),
        C("PSF fit, sidelobe level, noise penalty, LAS", f"{w} .stat-chips", "l"),
        C("Exact: use every dump for the PSF", f'{w} label:has-text("Exact")', "r"),
        C("Station layout: click a station to flag it", card("Station layout"), "tl"),
        C("Active stations (flagged stations are excluded)", f"{w} .count-badge", "t"),
        C("Layout zoom: whole array or core", '[aria-label="Layout zoom presets"]', "l"),
        C("uv coverage of the track", card("uv coverage"), "tl"),
        C("uv zoom", '[aria-label="uv zoom"]', "r"),
        C("Synthesised PSF and fitted beam", card("Synthesised PSF"), "tl"),
        C("PSF stretch: asinh, dB, linear", f"{card('Synthesised PSF')} .seg", "t"),
        C("PSF cuts and uv weight distribution", card("PSF cuts"), "tl"),
        C("Download a panel as PNG", f'{card("Station layout")} button:has-text("PNG")', "t"),
    ]
    r.annotated(shot, page, tab_region(page), callouts, legend="bottom")


def shot_tab_beam(r: Runner, shot: Shot) -> None:
    page = r.fresh()
    tab(page, "Beam & track")
    w = ".workspace"
    callouts = [
        C("Start time (UTC); empty = centred on transit", f"{w} .toolbar input >> nth=0", "b"),
        C("Minimum elevation", f"{w} .toolbar input >> nth=1", "b"),
        C("Site latitude and track timing", f"{w} .toolbar >> text=/track centred/", "b"),
        C("Primary-beam power vs offset, with the image edge", card("Primary beam power"), "tl"),
        C(
            "Provenance badge (Est = planner estimate)",
            f"{card('Primary beam power')} .plot-card-head >> text=Est",
            "t",
        ),
        C("Elevation vs hour angle: full day, observed track, transit", card("Elevation"), "tl"),
        C(
            "Bandwidth and time smearing at the PB half power and image edges",
            card("Bandwidth & time smearing"),
            "tl",
        ),
        C("Download the plot as PNG", f'{card("Elevation")} button:has-text("PNG")', "l"),
    ]
    r.annotated(shot, page, tab_region(page), callouts, legend="bottom")


def shot_tab_spectrum(r: Runner, shot: Shot) -> None:
    page = r.fresh()
    tab(page, "Spectrum")
    w = ".workspace"
    callouts = [
        C(
            "Observed band, channels and per-channel rms",
            f'{w} .toolbar > span:has-text("channels of")',
            "top",
        ),
        C("Show OH maser line markers", f'{w} .toolbar label:has-text("OH")', "b"),
        C("Download either plot as PNG", f'{w} .toolbar button:text-is("PNG (band)")', "r"),
        C(
            "Receiver coverage: bands, observed band (drag to move) and model spectra",
            card("Receiver coverage"),
            "tl",
        ),
        C("Receivers of the telescope", card("Receiver coverage"), "c", at=(2, 90)),
        C("Observed band", card("Receiver coverage"), "c", at=(2, 135)),
        C(
            "Observed band: channels, spectral lines, velocity axis and the 5σ point-source limit",
            card("Observed band", exact=True),
            "tl",
        ),
        C(
            "Hover read-out; click sends the channel to the Sky tab",
            f"{w} >> text=/Hover the band/",
            "l",
        ),
    ]
    r.annotated(shot, page, tab_region(page), callouts, legend="bottom")


def shot_tab_config(r: Runner, shot: Shot) -> None:
    page = r.fresh(height=1350)
    tab(page, "Config")
    w = ".workspace"
    cards = f"{w} .cfg-card"
    callouts = [
        C(
            "Open a planner session or SKASim config (drop or browse)",
            f"{cards} >> nth=0",
            "tl",
        ),
        C(
            "Load a config from a server path",
            '[aria-label="SKASim config path on the server"]',
            "l",
        ),
        C(
            "Output directory written into the config",
            '[aria-label="SKASim output directory"]',
            "r",
        ),
        C("SKASim random seed", '[aria-label="Random seed"]', "r"),
        C("Options stored in the config", f"{cards} .switch-row >> nth=0", "r"),
        C("Run bundle contents", f"{cards} .file-row >> nth=0", "l"),
        C(
            "Download run bundle (.zip) or config only",
            f'{cards} button:has-text("Download run bundle")',
            "l",
        ),
        C("Observation summary (.md / .json)", f'{cards} button:text-is(".json")', "r"),
        C("Save planner session", f'{cards} button:has-text("Save planner session")', "l"),
        C("Commands to run SKASim (copy buttons)", '[aria-label="Copy the command"] >> nth=0', "l"),
        C("Live SKASim config JSON (editable)", f"{w} .code-head", "l"),
        C("Copy or download the JSON", f'{w} .code-head button:has-text("Copy")', "b"),
    ]
    r.annotated(shot, page, r.region(page, w, (0, 0, 0, 0)), callouts, legend="bottom")


def shot_config_wsclean(r: Runner, shot: Shot) -> None:
    """The WSClean commands card of the Config tab, for the two-pass HI example."""
    page = r.fresh(height=1350)
    load_hi_example(page)
    tab(page, "Config")
    card = "#wsclean-commands"
    page.locator(card).scroll_into_view_if_needed()
    page.wait_for_selector(f"{card} .ws-cmd")
    wait_idle(page, pre_ms=300, extra_ms=400)
    callouts = [
        C("Provenance: SKASim rule (SKASim's build_wsclean_argv)", f"{card} .prov-tag", "r"),
        C("Pass tag, imager, spectral mode and image size", f"{card} .ws-pass-head >> nth=0", "l"),
        C("Copy one pass's command", f'{card} [aria-label="Copy the cont command"]', "r"),
        C("The full WSClean command, one flag per line", f"{card} .ws-cmd >> nth=0", "l"),
        C("Copy every command, under its pass tag", f'{card} button:has-text("Copy all")', "l"),
        C(
            "Download wsclean_commands.sh (runs every pass on a SKASim run)",
            f'{card} button:has-text("wsclean_commands.sh")',
            "r",
        ),
        C("How to run the script after SKASim", f"{card} .ws-run .cmd-line", "l"),
    ]
    r.annotated(shot, page, r.region(page, card, 8), callouts, legend="right")


# --------------------------------------------------------------------------------------
# Shots: realization comparisons
# --------------------------------------------------------------------------------------

PLOT = ".sky-plot-group"


def sky_page(r: Runner) -> Page:
    page = r.fresh()
    rail(page, False)
    preview_options(page)
    return page


def sky_snap(r: Runner, page: Page) -> Image.Image:
    page.mouse.move(2, 2)
    page.wait_for_timeout(200)
    return r.snap(page, PLOT, (10, 14, 10, 8))


def shot_compare_pb(r: Runner, shot: Shot) -> None:
    page = sky_page(r)
    set_zoom(page, 0.5)
    a = sky_snap(r, page)
    pb_corrected(page, True)
    b = sky_snap(r, page)
    r.panels(
        shot,
        [
            (
                "Apparent (no PB correction)",
                "Restored image × primary beam: uniform noise, sources fade towards the edge "
                "· zoom 0.5×",
                a,
                PLOT,
                "PB corrected off, zoom 0.5",
            ),
            (
                "PB corrected",
                "Divided by the primary beam: true fluxes, noise rises off-axis · PB cutoff 20 % · "
                "zoom 0.5×",
                b,
                PLOT,
                "PB corrected on, PB cutoff 0.2, zoom 0.5",
            ),
        ],
        cols=2,
    )


def shot_compare_zoom(r: Runner, shot: Shot) -> None:
    page = sky_page(r)
    set_zoom(page, 0.25)
    a = sky_snap(r, page)
    set_zoom(page, 1)
    b = sky_snap(r, page)
    page.locator('[aria-label="Centre on model"]').select_option(label="FR II radio galaxy")
    wait_idle(page)
    set_zoom(page, 8)
    c = sky_snap(r, page)
    r.panels(
        shot,
        [
            (
                "Zoom 0.25×",
                "Field beyond the image: models outside the imaged FoV box are shown",
                a,
                PLOT,
                "zoom 0.25",
            ),
            ("Zoom 1×", "The whole imaging-pass field of view", b, PLOT, "zoom 1"),
            (
                "Zoom 8×",
                "Centred on the FR II radio galaxy (Go to model)",
                c,
                PLOT,
                "Go to model: FR II radio galaxy, zoom 8",
            ),
        ],
        cols=3,
    )


def shot_compare_pb_cutoff(r: Runner, shot: Shot) -> None:
    page = sky_page(r)
    pb_corrected(page, True)
    set_zoom(page, 0.25)
    preview_options(page, pb_cutoff="0")
    a = sky_snap(r, page)
    preview_options(page, pb_cutoff="0.2")
    b = sky_snap(r, page)
    r.panels(
        shot,
        [
            (
                "PB cutoff: None",
                "PB corrected, zoom 0.25×: noise grows without bound off-axis",
                a,
                PLOT,
                "PB corrected, PB cutoff None, zoom 0.25",
            ),
            (
                "PB cutoff: 20 %",
                "PB corrected, zoom 0.25×: blanked where the beam power is < 20 %",
                b,
                PLOT,
                "PB corrected, PB cutoff 0.2, zoom 0.25",
            ),
        ],
        cols=2,
    )


def shot_compare_products(r: Runner, shot: Shot) -> None:
    page = sky_page(r)
    page.locator('[aria-label="Centre on model"]').select_option(label="FR II radio galaxy")
    wait_idle(page)
    set_zoom(page, 4)
    product(page, "Model × PB")
    a = sky_snap(r, page)
    product(page, "Restored")
    b = sky_snap(r, page)
    sec = section(page, "effects")
    sec.locator('.switch-row:has-text("CLEAN residuals") input[role="switch"]').check()
    wait_idle(page, pre_ms=600, extra_ms=600)
    c = sky_snap(r, page)
    sec.locator('.switch-row:has-text("CLEAN residuals") input[role="switch"]').uncheck()
    wait_idle(page, pre_ms=600, extra_ms=400)
    product(page, "Dirty")
    d = sky_snap(r, page)
    r.panels(
        shot,
        [
            (
                "Model × PB",
                "The sky model seen through the primary beam",
                a,
                PLOT,
                "Image product: Model × PB",
            ),
            (
                "Restored",
                "Ideal CLEAN: model convolved with the fitted beam, plus noise",
                b,
                PLOT,
                "Image product: Restored",
            ),
            (
                "Restored + CLEAN residuals",
                "Imaging effects → CLEAN residuals on",
                c,
                PLOT,
                "Image product: Restored, CLEAN residuals on",
            ),
            (
                "Dirty",
                "Model convolved with the dirty beam (PSF sidelobes), plus noise",
                d,
                PLOT,
                "Image product: Dirty",
            ),
        ],
        cols=2,
    )


def shot_compare_colour(r: Runner, shot: Shot) -> None:
    page = sky_page(r)
    set_zoom(page, 2)
    out = []
    for preset, stretch, sub in (
        ("Auto", "asinh", "asinh stretch, noise-anchored default"),
        ("Faint", "asinh", "asinh stretch, emphasises the noise floor and faint emission"),
        ("Min–Max", "linear", "linear stretch over the full data range"),
    ):
        display_panel(page, True)
        page.locator('[aria-label="Display stretch"]').select_option(stretch)
        page.locator(f'[aria-label="Scale clip preset"] button:text-is("{preset}")').click()
        display_panel(page, False)
        wait_idle(page)
        out.append(
            (
                f"{preset} · {stretch}",
                sub,
                sky_snap(r, page),
                PLOT,
                f"Scale preset {preset}, stretch {stretch}, zoom 2",
            )
        )
    models = section(page, "models")
    remove = models.locator('button[title="Remove model"]')
    while remove.count() > 0:
        remove.first.click()
        wait_idle(page)
    set_zoom(page, 1)
    display_panel(page, True)
    page.locator('[aria-label="Display stretch"]').select_option("asinh")
    page.locator('[aria-label="Scale clip preset"] button:text-is("Auto")').click()
    display_panel(page, False)
    wait_idle(page)
    out.append(
        (
            "Auto · asinh on an empty field",
            "Thermal noise only · scale −2.5σ to +4σ · zoom 1×",
            sky_snap(r, page),
            PLOT,
            "Demo models removed, scale preset Auto, stretch asinh, zoom 1",
        )
    )
    r.panels(shot, out, cols=2)


def psf_snap(r: Runner, page: Page) -> Image.Image:
    return r.snap(page, card("Synthesised PSF"), 4)


def chip_text(page: Page) -> str:
    chips = page.locator(".workspace .stat-chip").all_inner_texts()
    psf = next((c for c in chips if c.startswith("PSF")), "")
    pen = next((c for c in chips if c.startswith("Penalty")), "")
    return f"{psf} · noise {pen.lower()}".replace("\n", " ")


def shot_compare_psf(r: Runner, shot: Shot) -> None:
    page = r.fresh()
    tab(page, "Array & PSF")
    robust = page.locator('.workspace [aria-label="Briggs robust"]')
    out = []
    set_range(robust, 2)
    wait_idle(page, pre_ms=800, extra_ms=800)
    out.append(
        (
            "Natural (robust +2)",
            chip_text(page),
            psf_snap(r, page),
            card("Synthesised PSF"),
            "Briggs robust 2",
        )
    )
    set_range(robust, 0)
    wait_idle(page, pre_ms=800, extra_ms=800)
    out.append(
        (
            "Briggs robust 0",
            chip_text(page),
            psf_snap(r, page),
            card("Synthesised PSF"),
            "Briggs robust 0",
        )
    )
    sec = section(page, "imaging")
    flags = sec.locator("textarea.wsclean-flags-box")
    flags.click()
    flags.fill("-niter 10000\n-taper-gaussian 4asec")
    flags.press("Control+Enter")
    page.locator('[aria-label="Observation plan title"]').click()
    wait_idle(page, pre_ms=900, extra_ms=900)
    out.append(
        (
            "Briggs 0 + 4″ Gaussian taper",
            chip_text(page),
            psf_snap(r, page),
            card("Synthesised PSF"),
            "Briggs robust 0, -taper-gaussian 4asec",
        )
    )
    r.panels(shot, out, cols=3)


def shot_compare_uv(r: Runner, shot: Shot) -> None:
    page = r.fresh()
    tab(page, "Array & PSF")
    dur = page.locator('[aria-label="Observation duration in h"]')
    out = []
    for hours, title in (("0.25", "15 min snapshot"), ("1", "1 h track"), ("8", "8 h track")):
        set_number(dur, hours)
        wait_idle(page, pre_ms=900, extra_ms=900)
        out.append(
            (
                title,
                f"SKA-MID AA*, Dec −30°, centred on transit · {chip_text(page)}",
                r.snap(page, card("uv coverage"), 4),
                card("uv coverage"),
                f"Observation duration {hours} h",
            )
        )
    r.panels(shot, out, cols=3)


def shot_compare_spectrum(r: Runner, shot: Shot) -> None:
    page = r.fresh()
    tab(page, "Spectrum")
    a = r.snap(page, card("Receiver coverage"), 4)
    # SKA-LOW observatory defaults to the full 50-350 MHz band; narrow it to 75 MHz at 150 MHz
    # (with the full band the UI draws the band label over the "Observed" row label).
    section(page, "telescope").locator('button.chip:text-is("SKA-LOW")').click()
    wait_idle(page, pre_ms=1200, extra_ms=800)
    section(page, "observation")
    set_number(page.locator('[aria-label="Bandwidth in MHz"]'), "75")  # narrow first
    wait_idle(page)
    set_number(page.locator('[aria-label="Centre frequency in MHz"]'), "150")
    wait_idle(page, pre_ms=800, extra_ms=1000)
    b = r.snap(page, card("Receiver coverage"), 4)
    r.panels(
        shot,
        [
            (
                "SKA-MID AA* (worked example)",
                "Bands 1–5b, observing 810 MHz at 1.355 GHz in Band 2",
                a,
                card("Receiver coverage"),
                "default worked example",
            ),
            (
                "SKA-LOW AA*",
                "One 50–350 MHz receiver, observing 75 MHz at 150 MHz",
                b,
                card("Receiver coverage"),
                "Observatory SKA-LOW, centre 150 MHz, bandwidth 75 MHz",
            ),
        ],
        cols=1,
    )


def recenter_canvas(r: Runner, page: Page, target_l_deg: float, target_m_deg: float) -> None:
    """Click the sky canvas so the view centres on ``(target_l_deg, target_m_deg)``."""
    x0, y0, x1, y1 = element_box(page, CANVAS)
    w, h = x1 - x0, y1 - y0
    size = float(r.meta["size"])
    fov = float(r.meta["fov_deg"])
    cur_l = float(r.meta.get("center_l_deg", 0.0))
    cur_m = float(r.meta.get("center_m_deg", 0.0))
    cx = x0 + (size / 2.0 + 0.5) * (w / size)
    cy = y0 + (size / 2.0 + 0.5) * (h / size)
    px = cx - (target_l_deg - cur_l) * (w / fov)
    py = cy - (target_m_deg - cur_m) * (h / fov)
    page.mouse.click(px, py)
    wait_idle(page, pre_ms=400, extra_ms=400)


def shot_compare_move(r: Runner, shot: Shot) -> None:
    page = sky_page(r)
    set_zoom(page, 2)
    before = sky_snap(r, page)
    sec = section(page, "models")
    sec.locator('button[aria-label="Move FR II radio galaxy to phase centre"]').click()
    wait_idle(page, pre_ms=600, extra_ms=600)
    after = sky_snap(r, page)
    r.panels(
        shot,
        [
            (
                "Before: FR II off-axis at (+5′, +3′)",
                "Default demo field · FR II offset from the phase centre (0′, 0′) · zoom 2×",
                before,
                PLOT,
                "default demo field, zoom 2",
            ),
            (
                "After: Move model to phase centre",
                "FR II moved onto (0′, 0′) where PB = 100 % · other models stay put · zoom 2×",
                after,
                PLOT,
                "FR II moved to phase centre, zoom 2",
            ),
        ],
        cols=2,
    )


def _find_best_extended(
    sources: list[dict], center_ra: float, center_dec: float
) -> tuple[float, float, float, float]:
    """Return ``(l_deg, m_deg, flux_jy, extent_arcsec)`` of a bright, well-resolved extended AGN."""
    # Extended galaxies start with a point core (major_axis == 0, flat alpha >= -0.35) followed by
    # 4 (FR I/II) or 6 (bent tail) steep-spectrum arm Gaussians within ~80" of the core.
    dec0 = math.radians(center_dec)
    ra0 = math.radians(center_ra)
    candidates: list[tuple[float, float, float, float, float]] = []
    i = 0
    while i < len(sources):
        src = sources[i]
        if float(src.get("major_axis", 0.0)) == 0.0 and float(src.get("spec_index", -1.0)) >= -0.35:
            group = [src]
            j = i + 1
            while j < len(sources) and len(group) < 7:
                nxt = sources[j]
                sep_arcsec = (
                    math.hypot(
                        (float(nxt["ra"]) - float(src["ra"])) * math.cos(dec0),
                        float(nxt["dec"]) - float(src["dec"]),
                    )
                    * 3600.0
                )
                if (
                    float(nxt.get("major_axis", 0.0)) == 0.0
                    or float(nxt.get("spec_index", 0.0)) > -0.65
                    or sep_arcsec > 90.0
                ):
                    break
                group.append(nxt)
                j += 1
            if len(group) in (5, 7):
                tot_flux = sum(float(g["I"]) for g in group)
                ext = 0.0
                for a in group:
                    for b in group:
                        d = (
                            math.hypot(
                                (float(a["ra"]) - float(b["ra"])) * math.cos(dec0),
                                float(a["dec"]) - float(b["dec"]),
                            )
                            * 3600.0
                        )
                        if d > ext:
                            ext = d
                ra_c, dec_c = math.radians(float(src["ra"])), math.radians(float(src["dec"]))
                l_rad = math.cos(dec_c) * math.sin(ra_c - ra0)
                m_rad = math.sin(dec_c) * math.cos(dec0) - math.cos(dec_c) * math.sin(
                    dec0
                ) * math.cos(ra_c - ra0)
                score = ext * min(tot_flux, 0.05)
                candidates.append((score, math.degrees(l_rad), math.degrees(m_rad), tot_flux, ext))
            i = j
        else:
            i += 1
    if not candidates:
        raise ShotError("no extended radio galaxy found in synthetic background catalogue")
    candidates.sort(reverse=True)
    _, l_deg, m_deg, flux_jy, ext_arcsec = candidates[0]
    return l_deg, m_deg, flux_jy, ext_arcsec


def shot_compare_extended(r: Runner, shot: Shot) -> None:
    page = sky_page(r)
    section(page, "telescope").locator('button.chip:text-is("SKA-LOW")').click()
    wait_idle(page, pre_ms=1000, extra_ms=800)
    section(page, "observation")
    set_number(page.locator('[aria-label="Bandwidth in MHz"]'), "75")
    wait_idle(page)
    set_number(page.locator('[aria-label="Centre frequency in MHz"]'), "150")
    wait_idle(page, pre_ms=800, extra_ms=800)

    # Remove the three demo models so only the synthetic background is shown.
    sec_m = section(page, "models")
    while sec_m.locator('button[title="Remove model"]').count() > 0:
        sec_m.locator('button[title="Remove model"]').first.click()
        wait_idle(page, pre_ms=300, extra_ms=300)

    # Sharpen the SKA-LOW beam slightly (Briggs -0.5) and auto-fill FoV + Cell.
    sec_i = section(page, "imaging")
    set_range(sec_i.locator('input[type="range"]').first, -0.5)
    wait_idle(page, pre_ms=600, extra_ms=600)
    sec_i.locator(
        '[role="group"][aria-label="Auto-fill image geometry"] button:has-text("FoV + Cell")'
    ).click()
    wait_idle(page, pre_ms=800, extra_ms=800)

    # This field and seed include a galaxy large enough to resolve at 150 MHz.
    sec_m = section(page, "models")
    sec_m.locator('[aria-label="Background field diameter"]').select_option("0.25")
    sec_m.locator('[aria-label="Background source density"]').select_option("1000")
    sec_m.locator('[aria-label="Background realization seed"]').select_option("2")
    ext_cb = sec_m.locator(
        'label:has-text("Include extended radio galaxies") input[type="checkbox"]'
    )
    ext_cb.check()
    sec_m.locator('button:has-text("Add background sources")').click()
    wait_idle(page, pre_ms=1000, extra_ms=1000)

    sid = r.bg_resp.get("session_id")
    if not sid:
        raise ShotError("missing session_id from /api/models/background response")
    cat_resp = page.request.get(
        f"{r.url}/api/models/synthetic_background/catalogue?session_id={sid}"
    )
    if not cat_resp.ok:
        raise ShotError(f"failed to fetch synthetic background catalogue: {cat_resp.status}")
    sources = cat_resp.json()
    l_deg, m_deg, flux_jy, ext_arcsec = _find_best_extended(
        sources, float(r.meta["center_ra_deg"]), float(r.meta["center_dec_deg"])
    )

    # Centre on the extended radio galaxy and zoom in so its lobes/structure are clear.
    recenter_canvas(r, page, l_deg, m_deg)
    set_zoom(page, 16)
    recenter_canvas(r, page, l_deg, m_deg)
    set_zoom(page, 64)
    recenter_canvas(r, page, l_deg, m_deg)
    with_ext = sky_snap(r, page)

    # Now switch extended radio galaxies OFF and regenerate with the exact same seed.
    ext_cb.uncheck()
    sec_m.locator('button:has-text("Add background sources")').click()
    wait_idle(page, pre_ms=1000, extra_ms=1000)
    without_ext = sky_snap(r, page)

    r.panels(
        shot,
        [
            (
                "Without extended radio galaxies",
                "SKA-LOW AA* · 150 MHz · Briggs −0.5 · 25% PB, 1,000 deg⁻², seed 2 · "
                "single Gaussians",
                without_ext,
                PLOT,
                "SKA-LOW AA*, 150 MHz, Briggs -0.5, 25% PB, 1,000 deg⁻², seed 2, "
                "extended off, zoom 64",
            ),
            (
                "With extended radio galaxies",
                f"Same galaxy ({flux_jy * 1e3:.0f} mJy at 150 MHz, {ext_arcsec:.0f}″ span) · "
                "core + arms · "
                "zoom 64×",
                with_ext,
                PLOT,
                "SKA-LOW AA*, 150 MHz, Briggs -0.5, 25% PB, 1,000 deg⁻², seed 2, "
                "extended on, zoom 64",
            ),
        ],
        cols=2,
    )


# --------------------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------------------

SHOTS = [
    Shot("header", "Header bar", "getting-started/index.md", "Starting the planner", shot_header),
    Shot(
        "menu-export",
        "Export menu",
        "user/sessions-export.md",
        "Exporting for SKASim",
        shot_menu_export,
    ),
    Shot(
        "menu-help",
        "Help: provenance legend and shortcuts",
        "user/results-tabs.md",
        "Results column & compact Results band",
        shot_menu_help,
    ),
    Shot(
        "menu-quick-setup",
        "Quick setup menu",
        "getting-started/index.md",
        "Your first plan in 5 minutes",
        shot_menu_quick_setup,
    ),
    Shot(
        "setup-telescope",
        "Telescope section",
        "user/telescope-array.md",
        "Packaged telescope registry",
        shot_setup_telescope,
    ),
    Shot(
        "setup-spectral",
        "Spectral setup section",
        "user/observation.md",
        "Spectral setup",
        shot_setup_spectral,
    ),
    Shot(
        "setup-time",
        "Observation time section",
        "user/observation.md",
        "Observation time, dump time & RMS solver",
        shot_setup_time,
    ),
    Shot(
        "setup-models",
        "Target & sky models section",
        "user/sky-models.md",
        "Managing loaded models",
        shot_setup_models,
    ),
    Shot(
        "setup-imaging",
        "Imaging passes section",
        "user/imaging-passes.md",
        "Managing multiple passes",
        shot_setup_imaging,
    ),
    Shot(
        "setup-noise",
        "Noise & engine section",
        "user/observation.md",
        "Noise & engine",
        shot_setup_noise,
    ),
    Shot(
        "setup-effects",
        "Imaging effects section (all effects on)",
        "user/imaging-effects.md",
        "(top of page)",
        shot_setup_effects,
    ),
    Shot("sky-toolbar", "Sky tab toolbar", "user/results-tabs.md", "1. Sky tab", shot_sky_toolbar),
    Shot("sky-viewer", "Sky viewer", "user/results-tabs.md", "1. Sky tab", shot_sky_viewer),
    Shot(
        "sky-display-colour",
        "Display panel: colour scale",
        "user/results-tabs.md",
        "1. Sky tab",
        shot_sky_display_colour,
    ),
    Shot(
        "sky-display-overlays",
        "Display panel: overlays and export",
        "user/results-tabs.md",
        "1. Sky tab",
        shot_sky_display_overlays,
    ),
    Shot(
        "results-rail",
        "Results column",
        "user/results-tabs.md",
        "Results column & compact Results band",
        shot_results_rail,
    ),
    Shot(
        "results-band",
        "Compact Results band",
        "user/results-tabs.md",
        "Results column & compact Results band",
        shot_results_band,
    ),
    Shot(
        "tab-array-psf",
        "Array & PSF tab",
        "user/results-tabs.md",
        "3. Array & PSF tab",
        shot_tab_array,
    ),
    Shot(
        "tab-beam-track",
        "Beam & track tab",
        "user/results-tabs.md",
        "4. Beam & track tab",
        shot_tab_beam,
    ),
    Shot(
        "tab-spectrum", "Spectrum tab", "user/results-tabs.md", "2. Spectrum tab", shot_tab_spectrum
    ),
    Shot(
        "tab-config",
        "Config tab",
        "user/sessions-export.md",
        "Live JSON editor (skasim-plan.json)",
        shot_tab_config,
    ),
    Shot(
        "config-wsclean",
        "WSClean commands card",
        "user/imaging-passes.md",
        "Exporting the WSClean commands",
        shot_config_wsclean,
    ),
    Shot(
        "compare-pb-correction",
        "Apparent vs PB corrected",
        "getting-started/use-cases.md",
        "8. Primary-beam correction and noise amplification",
        shot_compare_pb,
    ),
    Shot(
        "compare-zoom",
        "Zoom 0.25× vs 1× vs 8×",
        "getting-started/use-cases.md",
        "7. Exploring sky models outside the imaged field",
        shot_compare_zoom,
    ),
    Shot(
        "compare-pb-cutoff",
        "PB cutoff None vs 20 %",
        "getting-started/use-cases.md",
        "8. Primary-beam correction and noise amplification",
        shot_compare_pb_cutoff,
    ),
    Shot(
        "compare-image-products",
        "Model × PB vs Restored vs CLEAN residuals vs Dirty",
        "user/imaging-effects.md",
        "CLEAN residuals",
        shot_compare_products,
    ),
    Shot(
        "compare-colour-scale",
        "Colour-scale presets",
        "user/results-tabs.md",
        "1. Sky tab",
        shot_compare_colour,
    ),
    Shot(
        "compare-psf-weighting",
        "Natural vs Briggs vs tapered PSF",
        "user/imaging-passes.md",
        "Weighting and uv range",
        shot_compare_psf,
    ),
    Shot(
        "compare-uv-track",
        "Short vs long track uv coverage",
        "physics/models.md",
        "2. UV coverage, Briggs weighting & taper",
        shot_compare_uv,
    ),
    Shot(
        "compare-spectrum-telescope",
        "SKA-MID vs SKA-LOW receiver coverage",
        "user/results-tabs.md",
        "2. Spectrum tab",
        shot_compare_spectrum,
    ),
    Shot(
        "compare-move-to-center",
        "Move model to phase centre: before and after",
        "user/sky-models.md",
        "Managing loaded models",
        shot_compare_move,
    ),
    Shot(
        "compare-extended-galaxies",
        "Background sources without vs with extended radio galaxies at 150 MHz",
        "physics/sky-population.md",
        "2.6 Extended radio galaxies",
        shot_compare_extended,
    ),
]


def wait_for_health(url: str, timeout_s: float = 60.0) -> None:
    deadline = time.monotonic() + timeout_s
    last: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/api/health", timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except Exception as exc:  # noqa: BLE001 - keep polling until the deadline
            last = exc
        time.sleep(0.3)
    raise RuntimeError(f"Server did not become healthy at {url}: {last}")


def run(url: str, out_dir: Path, chrome: str, only: set[str] | None) -> dict[str, dict]:
    failures = []
    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=chrome,
            headless=True,
            args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
        )
        runner = Runner(browser, url, out_dir)
        for shot in SHOTS:
            if only and shot.name not in only:
                continue
            print(f"[{shot.name}] {shot.title}", flush=True)
            try:
                shot.func(runner, shot)
            except Exception as exc:  # noqa: BLE001 - report every failing shot at the end
                failures.append((shot.name, exc))
                print(f"  FAILED: {exc}", flush=True)
        runner.close()
        browser.close()
    if failures:
        names = ", ".join(n for n, _ in failures)
        raise SystemExit(f"{len(failures)} shot(s) failed: {names}")
    return runner.records


def write_catalogue(path: Path, records: dict[str, dict], out_dir: Path) -> None:
    rel = out_dir.relative_to(ROOT) if out_dir.is_relative_to(ROOT) else out_dir
    lines = [
        "# Annotated screenshot catalogue",
        "",
        "Generated by `scripts/docs_annotated_screenshots.py`. Images live in "
        f"`{rel}/`; each `<name>.webp` has a `<name>.json` sidecar `[{{n, label, selector}}]` "
        "(comparison images add `state`). Numbers below match the badges in the images.",
        "",
        "| Image | Docs page → section | Callouts | Size |",
        "|---|---|---:|---|",
    ]
    for shot in SHOTS:
        rec = records.get(shot.name)
        if rec is not None:
            lines.append(
                f"| [{shot.name}](#{shot.name}) | `docs/{shot.page}` → {shot.section} | "
                f"{len(rec['items'])} | {rec['w']}×{rec['h']} px, {rec['size'] / 1024:.0f} KiB |"
            )
    lines.append("")
    for shot in SHOTS:
        rec = records.get(shot.name)
        if rec is None:
            continue
        lines += [
            f"## {shot.name}",
            "",
            f"**{shot.title}** — `{shot.name}.webp`, best placed in `docs/{shot.page}` → "
            f"{shot.section}.",
            "",
        ]
        for it in rec["items"]:
            state = f" — _{it['state']}_" if it.get("state") else ""
            lines.append(f"{it['n']}. {it['label']}{state}")
        lines.append("")
    path.write_text("\n".join(lines))


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--url", help="Use a planner that is already running at this URL.")
    parser.add_argument("--port", type=int, default=8789)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--chrome", default=DEFAULT_CHROME)
    parser.add_argument(
        "--server-python",
        default=sys.executable,
        help="Python used to launch `python -m skasim_planner.cli serve`.",
    )
    parser.add_argument("--src-dir", type=Path, default=ROOT / "src")
    parser.add_argument("--only", help="Comma-separated shot names to (re)capture.")
    parser.add_argument("--catalogue", type=Path, help="Also write a Markdown catalogue here.")
    parser.add_argument("--list", action="store_true", help="List the shot names and exit.")
    parser.add_argument(
        "--catalogue-only",
        action="store_true",
        help="Only rewrite --catalogue from the images and sidecars already in --out-dir.",
    )
    args = parser.parse_args()
    if args.list:
        for shot in SHOTS:
            print(f"{shot.name:28} {shot.page:30} {shot.title}")
        return 0
    if args.catalogue_only:
        if not args.catalogue:
            parser.error("--catalogue-only needs --catalogue PATH")
        write_catalogue(args.catalogue, load_records(args.out_dir), args.out_dir)
        return 0
    only = {s.strip() for s in args.only.split(",")} if args.only else None
    if only and (unknown := only - {s.name for s in SHOTS}):
        parser.error(f"unknown shot(s): {', '.join(sorted(unknown))}")

    proc = None
    url = args.url
    if url is None:
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(
            filter(None, [str(args.src_dir), env.get("PYTHONPATH")])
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
        print(f"Starting server on {args.host}:{args.port} ...", flush=True)
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        url = f"http://{args.host}:{args.port}"
    try:
        wait_for_health(url)
        records = run(url, args.out_dir, args.chrome, only)
    finally:
        if proc is not None:
            print(f"Stopping server PID {proc.pid} ...", flush=True)
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
    if args.catalogue:
        if only:
            records = {**load_records(args.out_dir), **records}
        write_catalogue(args.catalogue, records, args.out_dir)
    return 0


def load_records(out_dir: Path) -> dict[str, dict]:
    records = {}
    for shot in SHOTS:
        meta, webp = out_dir / f"{shot.name}.json", out_dir / f"{shot.name}.webp"
        if meta.exists() and webp.exists():
            with Image.open(webp) as im:
                w, h = im.size
            records[shot.name] = {
                "size": webp.stat().st_size,
                "w": w,
                "h": h,
                "items": json.loads(meta.read_text()),
            }
    return records


if __name__ == "__main__":
    raise SystemExit(main())
