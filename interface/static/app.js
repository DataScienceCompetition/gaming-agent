const $ = (id) => document.getElementById(id);

let autoTimer = null;

const QUICK_ACTIONS = [
  { label: "Space (Start)", action: { kind: "sequence", params: { steps: [{ keys: ["Space"], duration_ms: 100 }] } } },
  { label: "Left", action: { kind: "sequence", params: { steps: [{ keys: ["ArrowLeft"], duration_ms: 0 }] } } },
  { label: "Right", action: { kind: "sequence", params: { steps: [{ keys: ["ArrowRight"], duration_ms: 0 }] } } },
  { label: "Up", action: { kind: "sequence", params: { steps: [{ keys: ["ArrowUp"], duration_ms: 0 }] } } },
  { label: "Down", action: { kind: "sequence", params: { steps: [{ keys: ["ArrowDown"], duration_ms: 0 }] } } },
  { label: "Wait / Release", action: { kind: "wait", params: { duration_ms: 1, release_inputs: true } } },
];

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

function renderState(state) {
  $("meta").textContent =
    `${state.game_id} | step ${state.step_index} | ${state.width}x${state.height} | score ${state.score}${state.done ? " | DONE" : ""}`;
  $("state-log").textContent = JSON.stringify(state, null, 2);
  $("img-raw").src = `/api/frame/raw.jpg?t=${Date.now()}`;
}

const quickContainer = $("quick-actions");
for (const item of QUICK_ACTIONS) {
  const btn = document.createElement("button");
  btn.className = "pill";
  btn.textContent = item.label;
  btn.onclick = async () => renderState(await api("/api/action", "POST", item.action));
  quickContainer.appendChild(btn);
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

$("btn-send-action").onclick = async () => {
  try {
    const payload = JSON.parse($("action-json").value);
    renderState(await api("/api/action", "POST", payload));
  } catch (err) {
    alert(`Invalid JSON: ${err.message}`);
  }
};

window.addEventListener("keydown", async (e) => {
  if (["TEXTAREA", "INPUT"].includes(document.activeElement.tagName)) return;
  const keyMap = {
    ArrowLeft: "ArrowLeft",
    ArrowRight: "ArrowRight",
    ArrowUp: "ArrowUp",
    ArrowDown: "ArrowDown",
    " ": "Space",
    Enter: "Enter",
  };
  if (keyMap[e.key]) {
    e.preventDefault();
    const action = { kind: "sequence", params: { steps: [{ keys: [keyMap[e.key]], duration_ms: 0 }] } };
    renderState(await api("/api/action", "POST", action));
  }
});

api("/api/state").then(renderState);
