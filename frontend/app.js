const state = { api: null, jobId: null, timer: null };

const $ = (id) => document.getElementById(id);
const modal = $("keyModal");
const defaults = {
  gemini: "gemini-3.6-flash",
  groq: "qwen/qwen3.8-27b",
  openrouter: "z-ai/glm-5.2:free",
  none: "",
};

function openKeyModal() {
  modal.classList.add("show");
  if (state.api) {
    $("apiProvider").value = state.api.provider;
    $("apiKey").value = state.api.key;
    $("apiModel").value = state.api.model;
  }
  $("apiKey").focus();
}

function closeKeyModal() {
  modal.classList.remove("show");
  $("apiKey").value = "";
}

function updateBadge() {
  if (!state.api) {
    $("apiBadge").textContent = "No API key yet — local rules only.";
    return;
  }
  $("apiBadge").textContent = state.api.provider === "none"
    ? "Using local rules only."
    : `Using ${state.api.provider.toUpperCase()} key for this job only.`;
}

function showError(message) {
  $("errorBox").textContent = message;
  $("errorBox").classList.remove("hidden");
}

function resetJobUi() {
  if (state.timer) clearInterval(state.timer);
  state.timer = null;
  state.jobId = null;
  $("progress").classList.add("hidden");
  $("result").classList.add("hidden");
  $("errorBox").classList.add("hidden");
  $("barFill").style.width = "0%";
  $("log").textContent = "";
  $("stage").textContent = "Starting…";
  $("start").disabled = false;
}

$("apiProvider").addEventListener("change", () => {
  $("apiModel").placeholder = defaults[$("apiProvider").value] || "Leave empty for default";
});

$("saveKey").addEventListener("click", () => {
  const provider = $("apiProvider").value;
  const key = $("apiKey").value.trim();
  if (provider !== "none" && !key) {
    showError("Please paste an API key, or choose Skip.");
    return;
  }
  state.api = { provider, key, model: $("apiModel").value.trim() };
  updateBadge();
  closeKeyModal();
  $("errorBox").classList.add("hidden");
});

$("skipKey").addEventListener("click", () => {
  state.api = { provider: "none", key: "", model: "" };
  updateBadge();
  closeKeyModal();
});

$("changeKey").addEventListener("click", openKeyModal);

$("voice").addEventListener("change", () => {
  $("fileName").textContent = $("voice").files[0]?.name || "";
});

$("scriptFile").addEventListener("change", async () => {
  const file = $("scriptFile").files[0];
  if (file) $("script").value = await file.text();
});

async function poll() {
  if (!state.jobId) return;
  try {
    const response = await fetch(`/api/jobs/${state.jobId}`);
    if (!response.ok) throw new Error(`status request failed (${response.status})`);
    const data = await response.json();
    $("progress").classList.remove("hidden");
    $("barFill").style.width = `${data.progress || 0}%`;
    $("stage").textContent = `${data.stage || "working"} · ${data.progress || 0}%`;
    $("log").textContent = (data.logs || []).join("\n");
    $("log").scrollTop = $("log").scrollHeight;
    if (data.state === "done") {
      clearInterval(state.timer);
      state.timer = null;
      $("progress").classList.add("hidden");
      $("result").classList.remove("hidden");
      const s = data.summary || {};
      $("summary").textContent = `${s.words || 0} words · ${s.cuts || 0} cuts · `
        + `${s.duration_s || 0}s output · ${s.denoiser || "enhanced"} · `
        + `${s.remaining_repeats || 0} repeats left`;
      $("downloadAudio").href = `/api/jobs/${state.jobId}/files/audio`;
      $("downloadReports").href = `/api/jobs/${state.jobId}/files/reports`;
    }
    if (data.state === "error") {
      clearInterval(state.timer);
      state.timer = null;
      $("progress").classList.add("hidden");
      showError(`Processing failed: ${data.error || "unknown error"}`);
    }
  } catch (error) {
    clearInterval(state.timer);
    state.timer = null;
    showError(String(error));
  }
}

$("start").addEventListener("click", async () => {
  $("errorBox").classList.add("hidden");
  const voice = $("voice").files[0];
  const script = $("script").value.trim();
  if (!voice) return showError("Choose an audio file first.");
  if (!script) return showError("Paste your script first.");
  if (!state.api) {
    openKeyModal();
    return showError("Enter an API key or choose Skip first.");
  }

  const form = new FormData();
  form.append("voice", voice);
  form.append("script", script);
  form.append("provider", state.api.provider);
  form.append("api_key", state.api.key);
  form.append("model", state.api.model);
  state.api = null;
  $("apiBadge").textContent = "Key released after this job.";

  $("start").disabled = true;
  $("progress").classList.remove("hidden");
  $("result").classList.add("hidden");
  $("stage").textContent = "Uploading…";
  try {
    const response = await fetch("/api/jobs", { method: "POST", body: form });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.detail || "upload failed");
    state.jobId = payload.job_id;
    state.timer = setInterval(poll, 1000);
    poll();
  } catch (error) {
    $("start").disabled = false;
    $("progress").classList.add("hidden");
    showError(String(error.message || error));
  }
});

$("newJob").addEventListener("click", () => {
  resetJobUi();
  openKeyModal();
});

openKeyModal();
