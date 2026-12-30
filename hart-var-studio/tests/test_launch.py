import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parent.parent / "kaggle" / "kaggle_launch.py"


def _launch():
    spec = importlib.util.spec_from_file_location("kaggle_launch", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_model_env_uses_harts_python_and_pins_not_kaggles():
    launch = _launch()
    venv, install = launch.env_commands()
    assert venv[venv.index("--python") + 1] == "3.10"  # HART's README; Kaggle is on 3.13
    assert install[install.index("--python") + 1] == str(launch.ENV_PYTHON)
    for pin in ("torch==2.3.0", "torchvision==0.18.0", "transformers==4.42.2", "numpy==1.26.4"):
        assert pin in install


def test_tunnel_url_is_found_in_cloudflared_output():
    launch = _launch()
    line = "2026-12-30T10:00:00Z INF |  https://calm-red-fox-tree.trycloudflare.com   |"
    assert launch.find_tunnel_url(line) == "https://calm-red-fox-tree.trycloudflare.com"
    assert launch.find_tunnel_url("INF Requesting new quick Tunnel on trycloudflare.com...") is None


def test_server_env_sees_project_and_fastervar_code_only():
    launch = _launch()
    env = launch.server_env({"PYTHONPATH": "/kaggle/other", "HART_STUDIO_MOCK": "1", "HOME": "/root"})
    assert "/kaggle/other" not in env["PYTHONPATH"]
    assert str(launch.PROJECT) in env["PYTHONPATH"] and str(launch.REPO / "hart") in env["PYTHONPATH"]
    assert "HART_STUDIO_MOCK" not in env
    assert env["HOME"] == "/root" and env["HART_WEIGHTS"] == str(launch.WEIGHTS)


URL_LINE = "INF |  https://calm-red-fox-tree.trycloudflare.com  |"
REGISTERED = "INF Registered tunnel connection connIndex=0 protocol=http2"


def _fake_cloudflared(monkeypatch, launch, lines):
    """A real child process that prints these lines and stays alive, like cloudflared."""
    code = f"import time\nfor l in {lines!r}: print(l, flush=True)\ntime.sleep(30)"
    monkeypatch.setattr(launch, "tunnel_command", lambda: [sys.executable, "-c", code])


def test_tunnel_is_returned_only_after_public_url_answers(monkeypatch):
    launch = _launch()
    _fake_cloudflared(monkeypatch, launch, [URL_LINE, REGISTERED])
    answers = iter([False, True])
    monkeypatch.setattr(launch, "is_reachable", lambda url: next(answers))
    monkeypatch.setattr(launch, "RETRY_SECONDS", 0.01)
    tunnel, url = launch.open_tunnel()
    tunnel.terminate()
    assert url == "https://calm-red-fox-tree.trycloudflare.com"
    assert next(answers, "used up") == "used up"


def test_unregistered_tunnel_fails_with_cloudflared_log(monkeypatch):
    launch = _launch()
    _fake_cloudflared(monkeypatch, launch, [URL_LINE, "ERR failed to dial to edge"])
    monkeypatch.setattr(launch, "is_reachable", lambda url: pytest.fail("must wait for registration"))
    monkeypatch.setattr(launch, "REGISTER_TIMEOUT", 1)
    with pytest.raises(RuntimeError, match="failed to dial to edge"):
        launch.open_tunnel()


def test_slow_dns_keeps_waiting_on_the_same_tunnel(monkeypatch, capsys):
    """Cloudflare may publish a new hostname minutes late; a new tunnel would restart that wait."""
    launch = _launch()
    _fake_cloudflared(monkeypatch, launch, [URL_LINE, REGISTERED])
    starts, popen = [], launch.subprocess.Popen
    monkeypatch.setattr(launch.subprocess, "Popen", lambda *a, **k: starts.append(1) or popen(*a, **k))
    answers = iter([False] * 5 + [True])
    monkeypatch.setattr(launch, "is_reachable", lambda url: next(answers))
    monkeypatch.setattr(launch, "RETRY_SECONDS", 0.01)
    tunnel, _ = launch.open_tunnel()
    tunnel.terminate()
    assert len(starts) == 1
    assert "waiting" in capsys.readouterr().out.lower()


def test_url_is_not_opened_before_public_dns_knows_it(monkeypatch):
    # An early lookup would make this machine remember "does not exist".
    launch = _launch()
    monkeypatch.setattr(launch, "dns_is_published", lambda host: False)
    monkeypatch.setattr(launch.urllib.request, "urlopen", lambda *a, **k: pytest.fail("too early"))
    assert launch.is_reachable("https://calm-red-fox-tree.trycloudflare.com") is False
