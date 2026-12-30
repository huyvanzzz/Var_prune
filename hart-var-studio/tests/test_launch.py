import importlib.util
from pathlib import Path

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
