"""Starts the real Base vs FasterVAR backend on Kaggle GPU T4 x2 and prints its public URL.

Run from kaggle/hart_studio.ipynb. It keeps running until the cell is stopped.
"""
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
WORK = Path(os.environ.get("HART_WORK", "/tmp/hart_studio"))
REPO, ENV, CLOUDFLARED = WORK / "FasterVAR", WORK / "env", WORK / "cloudflared"
ENV_PYTHON = ENV / "bin" / "python"
WEIGHTS = Path(os.environ.get("HART_WEIGHTS", "/tmp/hart_weights"))
FASTERVAR_COMMIT = "a85c8d66bebeffd60554f9a54fe88f8f60ed0e8f"
CLOUDFLARED_URL = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
PORT = 8000


def must(cmd, cwd=None):
    p = subprocess.run(cmd, cwd=cwd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if p.returncode:
        raise RuntimeError(f"{' '.join(map(str, cmd))}\n{p.stdout[-3000:]}")


def env_commands():
    """HART pins packages that have no builds for Kaggle's Python, so the model gets its own Python 3.10."""
    uv = [sys.executable, "-m", "uv"]
    return (
        [*uv, "venv", "-q", "--clear", "--python", "3.10", str(ENV)],
        [*uv, "pip", "install", "-q", "--python", str(ENV_PYTHON), "--only-binary", ":all:",
         "torch==2.3.0", "torchvision==0.18.0", "transformers==4.42.2", "accelerate==0.27.2", "numpy==1.26.4",
         "scipy", "lpips==0.1.4", "-r", str(PROJECT / "requirements-backend.txt")],
    )


def install_env():
    marker, wanted = ENV / "installed.txt", repr(env_commands())
    if marker.exists() and marker.read_text() == wanted:
        return
    must([sys.executable, "-m", "pip", "install", "-q", "uv"])
    for command in env_commands():
        must(command)
    marker.write_text(wanted)


def fetch_fastervar():
    if not (REPO / "hart").exists():
        REPO.mkdir(parents=True, exist_ok=True)
        must(["git", "init", "-q"], cwd=REPO)
        must(["git", "fetch", "-q", "--depth", "1", "https://github.com/sen-mao/FasterVAR", FASTERVAR_COMMIT], cwd=REPO)
        must(["git", "checkout", "-q", "FETCH_HEAD"], cwd=REPO)


def fetch_cloudflared():
    if not CLOUDFLARED.exists():
        part = CLOUDFLARED.with_suffix(".part")
        urllib.request.urlretrieve(CLOUDFLARED_URL, part)
        part.chmod(0o755)
        part.rename(CLOUDFLARED)


def download_weights():
    from huggingface_hub import snapshot_download

    for name in ("hart-0.7b-1024px", "Qwen2-VL-1.5B-Instruct"):
        snapshot_download(f"mit-han-lab/{name}", local_dir=str(WEIGHTS / name))


def server_env(base):
    env = {k: v for k, v in base.items() if k != "HART_STUDIO_MOCK"}
    env["PYTHONPATH"] = os.pathsep.join([str(PROJECT), str(REPO / "hart")])
    env["HART_WEIGHTS"] = str(WEIGHTS)
    return env


def find_tunnel_url(line):
    match = re.search(r"https://[a-z0-9]+(?:-[a-z0-9]+)+\.trycloudflare\.com", line)
    return match.group(0) if match else None


def wait_until_ready(server):
    while True:
        if server.poll() is not None:
            raise RuntimeError("The server stopped while starting. See the error above.")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/health", timeout=5).close()
            return
        except OSError:
            time.sleep(1)


def open_tunnel():
    tunnel = subprocess.Popen(
        [str(CLOUDFLARED), "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{PORT}"],
        text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    lines, found = [], threading.Event()

    def read():  # keeps draining, so cloudflared never blocks on a full pipe
        for line in tunnel.stdout:
            if not found.is_set():
                lines.append(line)
                if find_tunnel_url(line):
                    found.set()

    threading.Thread(target=read, daemon=True).start()
    if not found.wait(60):
        tunnel.terminate()
        raise RuntimeError("Cloudflare gave no URL within 60 s:\n" + "".join(lines[-20:]))
    return tunnel, find_tunnel_url(lines[-1])


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    print("1/3 Installing Python 3.10 environment and downloading about 11 GB of weights...", flush=True)
    with ThreadPoolExecutor(4) as pool:
        for job in [pool.submit(f) for f in (install_env, fetch_fastervar, fetch_cloudflared, download_weights)]:
            job.result()

    print("2/3 Loading the models and warming up...", flush=True)
    processes = [subprocess.Popen(
        [str(ENV_PYTHON), "-m", "uvicorn", "backend.server:app", "--factory", "--host", "127.0.0.1", "--port", str(PORT)],
        cwd=PROJECT, env=server_env(os.environ),
    )]
    try:
        wait_until_ready(processes[0])
        print("3/3 Opening the Cloudflare tunnel...", flush=True)
        tunnel, url = open_tunnel()
        processes.append(tunnel)
        print(f"\n===== READY =====\nBackend URL: {url}\nKeep this cell running.\n", flush=True)
        while all(p.poll() is None for p in processes):
            time.sleep(2)
        raise RuntimeError("The server or the tunnel stopped. Run this cell again.")
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        for p in processes:
            p.terminate()


if __name__ == "__main__":
    main()
