"use strict";

const $ = (id) => document.getElementById(id);
const STORAGE_KEY = "hart-studio-backend";

let backend = null;
let busy = false;
let lastResult = null;
let timerHandle = null;

const fmtMs = (v) => {
  if (v >= 1000) return `${(v / 1000).toFixed(2)} s`;
  return `${Math.round(v).toLocaleString("en-US")} ms`;
};

function showMessage(text) {
  const el = $("message");
  el.textContent = text;
  el.hidden = !text;
}

function setStatus(state, text) {
  $("status").dataset.state = state;
  $("status-text").textContent = text;
}

function refreshGenerateButton() {
  $("generate").disabled = busy || !backend;
}

function startTimers() {
  const t0 = performance.now();
  const update = () => {
    const s = ((performance.now() - t0) / 1000).toFixed(1) + "s";
    $("timer-base").textContent = s;
    $("timer-fast").textContent = s;
  };
  update();
  timerHandle = setInterval(update, 100);
}

function stopTimers() {
  if (timerHandle) {
    clearInterval(timerHandle);
    timerHandle = null;
  }
}

async function api(base, path, options) {
  let res;
  try {
    res = await fetch(base + path, options);
  } catch {
    throw new Error("Cannot reach backend. Check the URL and confirm the Kaggle notebook is running.");
  }
  const body = await res.json().catch(() => null);
  if (!res.ok) {
    const detail = body && body.detail;
    const text = Array.isArray(detail) ? detail.map((d) => d.msg).join("; ") : detail;
    throw new Error(text || `Backend returned HTTP ${res.status}.`);
  }
  if (!body) throw new Error("Response was not valid JSON from a HART backend.");
  return body;
}

async function connectBackend(rawUrl) {
  const url = rawUrl.trim().replace(/\/+$/, "");
  if (!url) return;
  backend = null;
  refreshGenerateButton();
  showMessage("");
  setStatus("connecting", "Connecting…");
  try {
    const health = await api(url, "/api/health");
    backend = url;
    $("backend").value = url;
    localStorage.setItem(STORAGE_KEY, url);
    if (health.mock_mode) {
      setStatus("mock", "Mock mode");
    } else {
      const names = (health.gpus || []).map((g) => g.name.replace(/^Tesla\s+/i, "")).join(" + ");
      setStatus("on", names ? `Connected · ${names}` : "Connected");
    }
  } catch (err) {
    setStatus("off", "Not connected");
    showMessage(err.message);
  }
  refreshGenerateButton();
}

$("connect-form").addEventListener("submit", (event) => {
  event.preventDefault();
  connectBackend($("backend").value);
});

$("random-seed").addEventListener("click", () => {
  $("seed").value = Math.floor(Math.random() * 2 ** 31);
});

// Sample prompt chips
document.querySelectorAll(".chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    $("prompt").value = chip.dataset.prompt;
    $("prompt").focus();
  });
});

function showResult(r) {
  lastResult = r;
  for (const [key, branch] of [["base", r.base], ["fast", r.fastervar]]) {
    const img = $(`img-${key}`);
    img.src = branch.image_b64;
    img.hidden = false;
    $(`swipe-${key}`).src = branch.image_b64;
    $(`${key}-ar`).textContent = fmtMs(branch.ar_latency_ms);
    $(`${key}-e2e`).textContent = fmtMs(branch.e2e_latency_ms);
    $(`dl-${key}`).disabled = false;
  }

  const m = r.metrics;
  $("m-ar").textContent = `${m.ar_speedup.toFixed(2)}×`;
  $("m-e2e").textContent = `${m.e2e_speedup.toFixed(2)}×`;
  $("m-psnr").textContent = `${m.psnr_db.toFixed(2)}`;
  $("m-ssim").textContent = m.ssim.toFixed(4);
  $("m-lpips").textContent = m.lpips === null ? "—" : m.lpips.toFixed(4);

  const badge = $("badge-speedup");
  badge.textContent = `${m.ar_speedup.toFixed(2)}× AR`;
  badge.hidden = false;

  $("open-swipe").disabled = false;
}

$("generate-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (busy || !backend) return;

  busy = true;
  refreshGenerateButton();
  showMessage("");
  $("generate-label").textContent = "Generating…";
  document.body.classList.add("busy");
  startTimers();

  try {
    const result = await api(backend, "/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt: $("prompt").value,
        seed: Number($("seed").value),
        cfg_scale: Number($("cfg").value),
      }),
    });
    showResult(result);
  } catch (err) {
    showMessage(err.message);
  } finally {
    busy = false;
    stopTimers();
    document.body.classList.remove("busy");
    $("generate-label").textContent = "Generate";
    refreshGenerateButton();
  }
});

// Download PNG buttons
function downloadBranch(branchKey, filenamePrefix) {
  if (!lastResult) return;
  const branch = branchKey === "base" ? lastResult.base : lastResult.fastervar;
  const a = document.createElement("a");
  a.href = branch.image_b64;
  a.download = `${filenamePrefix}_seed${lastResult.seed}.png`;
  a.click();
}

$("dl-base").addEventListener("click", () => downloadBranch("base", "hart_base"));
$("dl-fast").addEventListener("click", () => downloadBranch("fast", "hart_fastervar"));

// Swipe comparison modal (also opens on clicking either generated image)
function openSwipeModal() {
  if (!lastResult) return;
  $("swipe-range").value = "50";
  $("swipe-stage").style.setProperty("--x", "50%");
  $("swipe").showModal();
}

$("open-swipe").addEventListener("click", openSwipeModal);
$("img-base").addEventListener("click", openSwipeModal);
$("img-fast").addEventListener("click", openSwipeModal);
$("close-swipe").addEventListener("click", () => $("swipe").close());

$("swipe").addEventListener("click", (event) => {
  if (event.target === $("swipe")) $("swipe").close();
});

$("swipe-range").addEventListener("input", (event) => {
  $("swipe-stage").style.setProperty("--x", `${event.target.value}%`);
});

// Restore saved backend URL (do not auto-spam errors on initial load)
const savedUrl = localStorage.getItem(STORAGE_KEY) || "";
if (savedUrl) {
  $("backend").value = savedUrl;
}
