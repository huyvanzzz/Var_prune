"""Drives the real frontend in Edge against a live mock backend."""
import functools
import http.server
import re
import socket
import threading
import time
from pathlib import Path

import pytest
import uvicorn

from backend.runners.base_runner import MockStudioEngine
from backend.server import create_app

sync_api = pytest.importorskip("playwright.sync_api")
expect = sync_api.expect
FRONTEND = Path(__file__).parent.parent / "frontend"


class FailsOnDemand(MockStudioEngine):
    def generate(self, prompt, seed, cfg_scale):
        if prompt == "fail":
            raise RuntimeError("CUDA out of memory")
        return super().generate(prompt, seed, cfg_scale)


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def urls():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    api = uvicorn.Server(
        uvicorn.Config(create_app(FailsOnDemand()), port=port, log_level="critical")
    )
    threading.Thread(target=api.run, daemon=True).start()
    web = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(QuietHandler, directory=str(FRONTEND))
    )
    threading.Thread(target=web.serve_forever, daemon=True).start()
    while not api.started:
        time.sleep(0.05)
    yield f"http://127.0.0.1:{web.server_port}/", f"http://127.0.0.1:{port}"
    api.should_exit = True
    web.shutdown()


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as p:
        try:
            b = p.chromium.launch(channel="msedge")
        except sync_api.Error as exc:
            pytest.skip(f"Edge is not available: {exc}")
        yield b
        b.close()


@pytest.fixture
def page(browser, urls):
    ctx = browser.new_context(viewport={"width": 1360, "height": 900})
    page = ctx.new_page()
    page.errors = []
    page.on("console", lambda m: page.errors.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: page.errors.append(str(e)))
    page.goto(urls[0])
    yield page
    ctx.close()


def _connect(page, urls):
    page.get_by_label("Backend URL").fill(urls[1] + "/")
    page.get_by_role("button", name="Connect").click()
    expect(page.locator("#status")).to_contain_text("Mock mode")


def test_generate_and_swipe_without_console_errors(page, urls):
    generate = page.get_by_role("button", name="Generate comparison")
    expect(generate).to_be_disabled()
    _connect(page, urls)
    page.get_by_label("Prompt").fill("a red apple")
    generate.click()
    expect(page.locator("#m-ar")).to_have_text("1.60×")
    expect(page.locator("#m-lpips")).to_have_text("—")
    for img in ("#img-base", "#img-fast"):
        assert page.locator(img).evaluate("e => e.naturalWidth") == 1024

    page.get_by_role("button", name="Compare by swiping").click()
    page.locator("#swipe-range").fill("25")
    clip = page.locator("#swipe-fast").evaluate("e => getComputedStyle(e).clipPath")
    assert re.search(r"\b25%", clip)
    page.keyboard.press("Escape")
    expect(page.locator("#swipe")).to_be_hidden()
    assert page.errors == []


def test_backend_url_survives_reload(page, urls):
    _connect(page, urls)
    page.reload()
    expect(page.get_by_label("Backend URL")).to_have_value(urls[1])


def test_generation_error_is_shown_and_ui_recovers(page, urls):
    _connect(page, urls)
    page.get_by_label("Prompt").fill("fail")
    button = page.get_by_role("button", name="Generate comparison")
    button.click()
    expect(page.locator("#message")).to_contain_text("CUDA out of memory")
    expect(button).to_be_enabled()


def test_unreachable_backend_is_reported(page):
    page.get_by_label("Backend URL").fill("http://127.0.0.1:9")
    page.get_by_role("button", name="Connect").click()
    expect(page.locator("#message")).to_contain_text("Cannot reach the backend")


def test_only_fastervar_and_no_method_controls(page):
    text = page.locator("body").inner_text().lower()
    assert "fastervar" in text and "depthvar" not in text
    assert page.locator("select, input[type=checkbox]").count() == 0


def test_no_horizontal_scroll_on_phone(page):
    page.set_viewport_size({"width": 390, "height": 800})
    assert page.evaluate("document.documentElement.scrollWidth") <= 390
