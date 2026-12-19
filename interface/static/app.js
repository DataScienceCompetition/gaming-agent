const $ = (id) => document.getElementById(id);

let autoTimer = null;
let cfgInitialized = false;

async function api(path, method = "GET", body = null) {
  const opts = { method, headers: {} };
  if (body !== null) {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body);
  }
  const res = await fetch(path, opts);
  const data = await res.json();
  if (!res.ok) {
    alert(data.error || "Request failed");
    throw new Error(data.error);
  }
  return data;
}

function refreshImages() {
  const ts = Date.now();
  $("img-raw").src = `/api/frame/raw.jpg?t=${ts}`;
  $("img-debug").src = `/api/frame/debug.jpg?t=${ts}`;
}

function renderState(state) {
  $("meta").textContent =
    `${state.game_id} | step ${state.step_index} | ${state.width}x${state.height} | score ${state.score}${state.done ? " | DONE" : ""}`;

  if (!cfgInitialized) {
    const t = state.transform;
    $("cfg-crop_top").value = t.crop_top;
    $("cfg-crop_bottom").value = t.crop_bottom;
    $("cfg-crop_left").value = t.crop_left;
    $("cfg-crop_right").value = t.crop_right;
    $("cfg-contrast").value = t.contrast;
    $("cfg-quantize_colors").value = t.quantize_colors;
    $("cfg-highlight_colour").value = t.highlight_colour;
    $("cfg-player_colour").value = state.player_colour;
    $("cfg-grayscale").checked = t.grayscale;
    $("cfg-show_grid").checked = t.show_grid;
    $("cfg-show_salient").checked = t.show_salient;
    cfgInitialized = true;
  }

  $("perception-log").textContent = JSON.stringify(
    { player_at: state.player_at, ...state.perception },
    null,
    2
  );
  $("action-log").textContent = JSON.stringify(
    { last_option: state.last_option, inputs: state.inputs, last_action: state.last_action },
    null,
    2
  );

  const container = $("default-options");
  container.innerHTML = "";
  for (const label of state.default_options) {
    const btn = document.createElement("button");
    btn.className = "pill";
    btn.textContent = label;
    btn.onclick = async () => renderState(await api("/api/option", "POST", { option: label }));
    container.appendChild(btn);
  }

  refreshImages();
}

$("btn-step").onclick = async () => renderState(await api("/api/step", "POST", {}));
$("btn-reset").onclick = async () => renderState(await api("/api/reset", "POST", {}));

$("btn-auto").onclick = () => {
  if (autoTimer) {
    clearInterval(autoTimer);
    autoTimer = null;
    $("btn-auto").textContent = "Auto-Play: Off";
  } else {
    $("btn-auto").textContent = "Auto-Play: On";
    autoTimer = setInterval(async () => {
      renderState(await api("/api/step", "POST", {}));
    }, 250);
  }
};

$("btn-apply-cfg").onclick = async () => {
  const payload = {
    crop_top: parseFloat($("cfg-crop_top").value) || 0,
    crop_bottom: parseFloat($("cfg-crop_bottom").value) || 0,
    crop_left: parseFloat($("cfg-crop_left").value) || 0,
    crop_right: parseFloat($("cfg-crop_right").value) || 0,
    contrast: parseFloat($("cfg-contrast").value) || 1.0,
    quantize_colors: parseInt($("cfg-quantize_colors").value, 10) || 0,
    highlight_colour: $("cfg-highlight_colour").value,
    player_colour: $("cfg-player_colour").value.trim(),
    grayscale: $("cfg-grayscale").checked,
    show_grid: $("cfg-show_grid").checked,
    show_salient: $("cfg-show_salient").checked,
  };
  renderState(await api("/api/config", "POST", payload));
};

$("btn-run-option").onclick = async () => {
  const val = $("custom-option").value.trim();
  if (val) {
    renderState(await api("/api/option", "POST", { option: val }));
  }
};

window.addEventListener("keydown", async (e) => {
  if (document.activeElement.tagName === "INPUT") return;
  const keyMap = {
    ArrowLeft: "hold ArrowLeft",
    ArrowRight: "hold ArrowRight",
    ArrowUp: "hold ArrowUp",
    ArrowDown: "hold ArrowDown",
    " ": "tap Space",
    Enter: "tap Enter",
  };
  if (keyMap[e.key]) {
    e.preventDefault();
    renderState(await api("/api/option", "POST", { option: keyMap[e.key] }));
  }
});

api("/api/state").then(renderState);
