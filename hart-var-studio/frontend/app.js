"use strict";
const $ = (id) => document.getElementById(id);
const STORAGE_KEY = "hart-studio-backend";
let backend = null;
let busy = false;

const ms = (v) => `${v.toLocaleString("en-US", { maximumFractionDigits: 0 })} ms`;

function showMessage(text) {
  $("message").textContent = text;
  $("message").hidden = !text;
}

function setStatus(state, text) {
  $("status").dataset.state = state;
  $("status").textContent = text;
}

function refreshButton() {
  $("generate").disabled = busy || !backend;
}

async function api(base, path, options) {
  let res;
  try {
    res = await fetch(base + path, options);
  } catch {
    throw new Error("Cannot reach the backend. Check the URL and that the Kaggle notebook is still running.");
  }
  const body = await res.json().catch(() => null);
  if (!res.ok) {
    const detail = body && body.detail;
    const text = Array.isArray(detail) ? detail.map((d) => d.msg).join("; ") : detail;
    throw new Error(text || `The backend answered with HTTP ${res.status}.`);
  }
  if (!body) throw new Error("This URL did not answer like a HART backend.");
  return body;
}

$("connect-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const url = $("backend").value.trim().replace(/\/+$/, "");
  backend = null;
  refreshButton();
  showMessage("");
  setStatus("off", "Connecting…");
  try {
    const health = await api(url, "/api/health");
    backend = url;
    $("backend").value = url;
    localStorage.setItem(STORAGE_KEY, url);
    if (health.mock_mode) setStatus("mock", "Mock mode: synthetic images and timings");
    else setStatus("on", `Connected: ${health.gpus.map((g) => g.name).join(", ")}`);
  } catch (err) {
    setStatus("off", "Not connected");
    showMessage(err.message);
  }
  refreshButton();
});

$("random-seed").addEventListener("click", () => {
  $("seed").value = Math.floor(Math.random() * 2 ** 31);
});

function showResult(r) {
  for (const [key, branch] of [["base", r.base], ["fast", r.fastervar]]) {
    $(`img-${key}`).src = $(`swipe-${key}`).src = branch.image_b64;
    $(`img-${key}`).hidden = false;
    $(`${key}-ar`).textContent = ms(branch.ar_latency_ms);
    $(`${key}-e2e`).textContent = ms(branch.e2e_latency_ms);
  }
  const m = r.metrics;
  $("m-ar").textContent = `${m.ar_speedup.toFixed(2)}×`;
  $("m-e2e").textContent = `${m.e2e_speedup.toFixed(2)}×`;
  $("m-psnr").textContent = m.psnr_db.toFixed(2);
  $("m-ssim").textContent = m.ssim.toFixed(4);
  $("m-lpips").textContent = m.lpips === null ? "—" : m.lpips.toFixed(4);
  $("open-swipe").disabled = false;
}

$("generate-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (busy || !backend) return;
  busy = true;
  refreshButton();
  showMessage("");
  $("generate").textContent = "Generating…";
  document.body.classList.add("busy");
  try {
    showResult(await api(backend, "/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt: $("prompt").value,
        seed: Number($("seed").value),
        cfg_scale: Number($("cfg").value),
      }),
    }));
  } catch (err) {
    showMessage(err.message);
  }
  busy = false;
  document.body.classList.remove("busy");
  $("generate").textContent = "Generate comparison";
  refreshButton();
});

$("open-swipe").addEventListener("click", () => $("swipe").showModal());
$("close-swipe").addEventListener("click", () => $("swipe").close());
$("swipe-range").addEventListener("input", (event) => {
  event.target.parentElement.style.setProperty("--x", `${event.target.value}%`);
});

$("backend").value = localStorage.getItem(STORAGE_KEY) || "";
