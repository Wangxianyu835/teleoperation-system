const state = {
  tasks: [],
  robots: [],
  results: null,
  inputs: null,
  filter: "suite",
  selectedMode: "visionpro",
  currentRun: null,
  pollTimer: null,
  staticMode: false,
};

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

function escapeHTML(value) {
  return String(value ?? "").replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[ch]));
}

async function loadJSON(path, options = {}) {
  const res = await fetch(path, { cache: "no-store", ...options });
  const type = res.headers.get("content-type") || "";
  const payload = type.includes("application/json") ? await res.json() : await res.text();
  if (!res.ok) {
    const message = typeof payload === "object" ? payload.error : payload;
    throw new Error(message || `${path}: HTTP ${res.status}`);
  }
  return payload;
}

function isoTime(value) {
  if (!value) return "—";
  return new Intl.DateTimeFormat("zh-CN", {
    month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit",
  }).format(new Date(value * 1000));
}

function formatBytes(value) {
  if (!Number.isFinite(value)) return "—";
  if (value < 1024 * 1024) return `${(value / 1024).toFixed(0)} KB`;
  return `${(value / 1024 / 1024).toFixed(1)} MB`;
}

function taskCard(task) {
  const suiteBadge = task.suite
    ? `<span class="badge suite">Suite ${String(task.suite).padStart(2, "0")}</span>`
    : "";
  return `
    <button class="task-card" data-task-id="${task.id}" type="button">
      <div class="task-body">
        <div class="task-index">${String(task.id).padStart(2, "0")}</div>
        <div class="task-meta"><span class="badge level">L${task.level}</span>${suiteBadge}</div>
        <h3>${escapeHTML(task.name)}</h3>
        <p>${escapeHTML(task.cn)} · ${escapeHTML(task.level_name.split("·")[1].trim())}</p>
      </div>
      <span class="task-arrow" aria-hidden="true">↗</span>
    </button>`;
}

function renderTasks() {
  const list = state.tasks.filter((task) => {
    if (state.filter === "all") return true;
    if (state.filter === "suite") return Boolean(task.suite);
    return String(task.level) === String(state.filter);
  });
  $("#task-grid").innerHTML = list.length
    ? list.map(taskCard).join("")
    : `<p class="empty">这个筛选下还没有任务。</p>`;
  $$(".task-card", $("#task-grid")).forEach((card) => {
    card.addEventListener("click", () => openTask(Number(card.dataset.taskId)));
  });
}

function renderRobots() {
  $("#robot-grid").innerHTML = state.robots.map((robot, index) => `
    <article class="robot-card">
      <div class="robot-monogram">${String(index + 1).padStart(2, "0")}</div>
      <div class="robot-body">
        <div class="tag">${escapeHTML(robot.class)}</div>
        <h3>${escapeHTML(robot.name)}</h3>
        <p>${escapeHTML(robot.hand)} · ${escapeHTML(robot.note)}</p>
        <div class="specs">
          <div><b>${robot.action_dim}</b><span>action dims</span></div>
          <div><b>${robot.hand_dof}</b><span>hand DOF</span></div>
          <div><b>${robot.arm_dof}</b><span>arm DOF / side</span></div>
        </div>
      </div>
    </article>`).join("");
}

function renderOverall() {
  const rows = state.results?.overall ?? [];
  $("#overall-cards").innerHTML = rows.map((row) => `
    <article class="overall-card" style="--accent:${escapeHTML(row.color)}">
      <div class="name"><span class="dot"></span>${escapeHTML(row.input)}</div>
      <div class="rate">${row.rate}<small>%</small></div>
      <div class="sub">${row.success}/${row.total} trials · ${row.time.toFixed(1)} s mean</div>
      <div class="bar"><i style="width:${row.rate}%"></i></div>
    </article>`).join("");
}

function taskResult(task) {
  if (!task.suite || !state.results) return null;
  return state.results.per_task.find((row) => row.suite_id === task.suite) ?? null;
}

function renderPerTask() {
  const rows = state.results?.per_task ?? [];
  $("#per-task-body").innerHTML = rows.map((row) => {
    const task = state.tasks.find((item) => item.slug === row.slug);
    const level = task ? `L${task.level}` : "—";
    const metric = (name) => {
      const item = row[name];
      const rate = item.success;
      return `<td><div class="metric"><b>${rate}%</b><span class="mini-bar" style="--bar:${rate >= 80 ? "#0f9d8a" : rate >= 50 ? "#2f6bff" : "#e28a3a"}"><i style="width:${rate}%"></i></span><span>${item.time == null ? "—" : item.time + " s"}</span></div></td>`;
    };
    return `<tr><td><b>${String(row.suite_id).padStart(2, "0")}</b> ${escapeHTML(row.name)}</td><td>${level}</td>${metric("MediaPipe")}${metric("Vision Pro")}${metric("FFG + LTA")}</tr>`;
  }).join("");
}

function openTask(id) {
  const task = state.tasks.find((item) => item.id === id);
  if (!task) return;
  const result = taskResult(task);
  const resultRows = result
    ? ["MediaPipe", "Vision Pro", "FFG + LTA"].map((name) => {
        const item = result[name];
        return `<div><span>${name}</span><b>${item.success}% · ${item.time == null ? "—" : item.time + " s"}</b></div>`;
      }).join("")
    : `<div><span>评测</span><b>不在当前 10 项主评测集</b></div>`;
  $("#modal-body").innerHTML = `
    <div class="modal-inner modal-text-only">
      <div class="modal-copy">
        <div class="task-meta"><span class="badge level">Level ${task.level}</span>${task.suite ? `<span class="badge suite">Suite ${String(task.suite).padStart(2, "0")}</span>` : ""}</div>
        <h3>${escapeHTML(task.name)}</h3>
        <p class="sub">${escapeHTML(task.cn)} · ${escapeHTML(task.level_name)}</p>
        <p>${escapeHTML(task.description)}</p>
        <p><b>成功判据.</b> ${escapeHTML(task.criteria)}</p>
        <div class="modal-results">${resultRows}</div>
      </div>
    </div>`;
  const modal = $("#task-modal");
  if (typeof modal.showModal === "function") modal.showModal();
  else modal.setAttribute("open", "");
}

function closeModal() {
  const modal = $("#task-modal");
  if (typeof modal.close === "function") modal.close();
  else modal.removeAttribute("open");
}

function bindFilters() {
  $$("#task-filters .chip").forEach((button) => {
    button.addEventListener("click", () => {
      $$("#task-filters .chip").forEach((item) => item.classList.remove("is-active"));
      button.classList.add("is-active");
      state.filter = button.dataset.level;
      renderTasks();
    });
  });
}

function selectedMode() {
  return state.inputs?.modes.find((mode) => mode.id === state.selectedMode);
}

function optionsForMode(mode, selected = null) {
  const records = mode?.recordings ?? [];
  if (!records.length) return `<option value="">暂无可用文件，请先上传</option>`;
  return records.map((item) => `
    <option value="${escapeHTML(item.id)}" ${item.id === selected ? "selected" : ""}>
      ${escapeHTML(item.label)} · ${formatBytes(item.size)}
    </option>`).join("");
}

function sideRecordingOptions(mode, side, selected = null) {
  const records = (mode?.recordings ?? []).filter((item) =>
    item.label.toLowerCase().includes(`_${side}_`) ||
    item.filename.toLowerCase().includes(`_${side}_`)
  );
  if (!records.length) return `<option value="">暂无${side === "left" ? "左" : "右"}手文件</option>`;
  return records.map((item) => `
    <option value="${escapeHTML(item.id)}" ${item.id === selected ? "selected" : ""}>
      ${escapeHTML(item.label)} · ${formatBytes(item.size)}
    </option>`).join("");
}

function calibrationOptions(items, selected = null) {
  if (!items?.length) return `<option value="">未找到标定文件</option>`;
  return items.map((item) => `
    <option value="${escapeHTML(item.id)}" ${item.id === selected ? "selected" : ""}>
      ${escapeHTML(item.label)}
    </option>`).join("");
}

function filePicker(mode, label, name) {
  return `
    <label class="upload-label">${escapeHTML(label)}
      <input class="file-upload" type="file" data-upload-mode="${escapeHTML(mode)}" data-upload-name="${escapeHTML(name)}">
    </label>`;
}

function renderInputModes() {
  const modes = state.inputs?.modes ?? [];
  $("#input-mode-grid").innerHTML = modes.map((mode) => {
    const live = mode.live ? "实时可用" : "实时不可用";
    const recordings = mode.recordings?.length || 0;
    return `
      <button type="button" class="input-mode-card ${mode.id === state.selectedMode ? "is-active" : ""}" data-mode="${mode.id}">
        <i>${mode.id === "mediapipe" ? "MP" : mode.id === "visionpro" ? "VP" : "FF"}</i>
        <span><b>${escapeHTML(mode.label)}</b><small>${escapeHTML(mode.description)}</small></span>
        <em class="${mode.live ? "ok" : "off"}">${live}</em>
        <em class="files">${recordings} 个录制</em>
      </button>`;
  }).join("");
  $$(".input-mode-card").forEach((button) => {
    button.addEventListener("click", () => {
      state.selectedMode = button.dataset.mode;
      renderInputModes();
      renderSourceFields();
      syncSourceAvailability();
    });
  });
}

function syncSourceAvailability() {
  const mode = selectedMode();
  const source = $("#source-type").value;
  const liveOption = $("#source-type").querySelector('option[value="live"]');
  const recordOption = $("#source-type").querySelector('option[value="recording"]');
  liveOption.disabled = !mode?.live;
  recordOption.disabled = !(mode?.recordings?.length || mode?.id === "ffg");
  if (source === "live" && liveOption.disabled) $("#source-type").value = "recording";
  if (source === "recording" && recordOption.disabled) $("#source-type").value = "live";
  const hasRecording = Boolean(mode?.recordings?.length);
  const unavailable =
    (source === "live" && !mode?.live) ||
    (source === "recording" && !hasRecording);
  const reasons = [...(mode?.reasons || [])];
  if (source === "recording" && !hasRecording) reasons.push("没有可用的录制文件");
  const reason = reasons.length ? `当前不可运行：${reasons.join("；")}` : "当前输入条件可用。";
  $("#capability-note").textContent = reason;
  $("#capability-note").classList.toggle("warn", unavailable);
  $("#run-submit").disabled = unavailable;
}

function renderSourceFields() {
  const mode = selectedMode();
  const source = $("#source-type").value;
  if (!mode) {
    $("#source-fields").innerHTML = "";
    return;
  }
  if (mode.id === "visionpro") {
    $("#source-fields").innerHTML = source === "live"
      ? `<label>Vision Pro IP<input id="vr-ip" type="text" placeholder="例如 192.168.1.100"></label>`
      : `<label>Vision Pro 录制<select id="recording-id">${optionsForMode(mode)}</select></label>${filePicker("visionpro", "上传 .h5 录制", "visionpro" )}`;
  } else if (mode.id === "mediapipe") {
    $("#source-fields").innerHTML = source === "live"
      ? `<label>摄像头编号<input id="camera-index" type="number" min="0" max="16" value="0"></label>`
      : `<label>MediaPipe 回放<select id="recording-id">${optionsForMode(mode)}</select></label>${filePicker("mediapipe", "上传 .npz 回放", "mediapipe")}`;
  } else {
    if (source === "recording") {
      $("#source-fields").innerHTML = `
        <div class="form-row two">
          <label>左手录制<select id="ffg-left-recording">${sideRecordingOptions(mode, "left")}</select></label>
          <label>右手录制<select id="ffg-right-recording">${sideRecordingOptions(mode, "right")}</select></label>
        </div>
        <div class="form-row two">
          <label>左手标定<select id="ffg-left-calibration">${calibrationOptions(mode.calibrations?.left)}</select></label>
          <label>右手标定<select id="ffg-right-calibration">${calibrationOptions(mode.calibrations?.right)}</select></label>
        </div>
        <div class="form-row two">
          <label>左手映射<select id="ffg-left-mapping">${optionsFromItems(mode.hand_mappings?.["h1_2"]?.left, "h1_2")}</select></label>
          <label>右手映射<select id="ffg-right-mapping">${optionsFromItems(mode.hand_mappings?.["h1_2"]?.right, "h1_2")}</select></label>
        </div>
        <details class="advanced"><summary>可选 LTA 回放</summary>
          <div class="form-row two">
            <label>TA 录制 .jsonl<select id="ta-replay"><option value="">不启用</option>${optionsForMode({ recordings: mode.ta_recordings })}</select></label>
            <label>TA 映射<select id="ta-map">${optionsFromItems(mode.ta_mappings?.[$("#robot-select").value] || [], "TA", true)}</select></label>
          </div>
          ${filePicker("ta", "上传 LTA 回放 .jsonl", "ta")}
        </details>
        <div class="form-row two">${filePicker("ffg", "上传 FFG .h5", "ffg")}${filePicker("calibration", "上传标定 .json", "calibration")}</div>`;
    } else {
      $("#source-fields").innerHTML = `
        <div class="form-row two">
          <label>左手串口<input id="ffg-left-port" type="text" placeholder="COM5"></label>
          <label>右手串口<input id="ffg-right-port" type="text" placeholder="COM6"></label>
        </div>
        <div class="form-row two">
          <label>左手标定<select id="ffg-left-calibration">${calibrationOptions(mode.calibrations?.left)}</select></label>
          <label>右手标定<select id="ffg-right-calibration">${calibrationOptions(mode.calibrations?.right)}</select></label>
        </div>
        <div class="form-row two">
          <label>左手映射<select id="ffg-left-mapping">${optionsFromItems(mode.hand_mappings?.["h1_2"]?.left, "h1_2")}</select></label>
          <label>右手映射<select id="ffg-right-mapping">${optionsFromItems(mode.hand_mappings?.["h1_2"]?.right, "h1_2")}</select></label>
        </div>
        <label>LTA 输入<select id="ta-mode"><option value="off">不启用</option><option value="recording">回放</option><option value="live">实时 CAN</option></select></label>
        <div id="ta-live-fields" class="form-row two hidden">
          <label>CAN 接口<input id="ta-can-interface" type="text" placeholder="socketcan"></label>
          <label>CAN 通道<input id="ta-can-channel" type="text" placeholder="can0"></label>
        </div>
        <label id="ta-map-label" class="hidden">TA 映射<select id="ta-map"></select></label>
        <div id="ta-replay-label" class="hidden"><label>TA 回放文件<input id="ta-replay-file" type="file" accept=".jsonl"></label></div>`;
      $("#ta-mode")?.addEventListener("change", () => {
        const value = $("#ta-mode").value;
        $("#ta-live-fields")?.classList.toggle("hidden", value !== "live");
        $("#ta-map-label")?.classList.toggle("hidden", value === "off");
        $("#ta-replay-label")?.classList.toggle("hidden", value !== "recording");
        $("#ta-map").innerHTML = optionsFromItems(
          mode.ta_mappings?.[$("#robot-select").value] || [],
          "TA",
          value === "off",
        );
      });
      $("#ta-map").innerHTML = optionsFromItems(
        mode.ta_mappings?.[$("#robot-select").value] || [],
        "TA",
        true,
      );
    }
  }
  $$(".file-upload").forEach((input) => input.addEventListener("change", handleUpload));
}

function optionsFromItems(items, fallback, includeEmpty = true) {
  const prefix = includeEmpty ? `<option value="">${fallback ? "使用示例/未配置" : "不选择"}</option>` : "";
  return prefix + (items || []).map((item) => `
    <option value="${escapeHTML(item.id)}">${escapeHTML(item.label)}</option>`).join("");
}

async function handleUpload(event) {
  const input = event.currentTarget;
  const file = input.files?.[0];
  if (!file) return;
  const message = $("#run-form-message");
  message.textContent = `正在上传 ${file.name}…`;
  try {
    const response = await loadJSON(
      `/api/uploads?mode=${encodeURIComponent(input.dataset.uploadMode)}&name=${encodeURIComponent(file.name)}`,
      { method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: file },
    );
    state.inputs = await loadJSON("/api/inputs");
    renderInputModes();
    renderSourceFields();
    message.textContent = `已上传 ${response.filename}，请在上方文件选择器中选择。`;
  } catch (error) {
    message.textContent = `上传失败：${error.message}`;
    message.classList.add("warn");
  }
}

function configureRunForm() {
  $("#robot-select").innerHTML = state.robots.map((robot) => `
    <option value="${escapeHTML(robot.id)}">${escapeHTML(robot.short || robot.name)}</option>`).join("");
  $("#task-select").innerHTML = state.tasks.map((task) => `
    <option value="${escapeHTML(task.slug)}">${String(task.id).padStart(2, "0")} · ${escapeHTML(task.name)} · L${task.level}</option>`).join("");
  $("#source-type").addEventListener("change", () => {
    renderSourceFields();
    syncSourceAvailability();
  });
  $("#robot-select").addEventListener("change", () => {
    if (state.selectedMode === "ffg") renderSourceFields();
  });
  renderInputModes();
  renderSourceFields();
  syncSourceAvailability();
  $("#run-form").addEventListener("submit", startRun);
  $("#run-cancel").addEventListener("click", cancelRun);
}

function fieldValue(id) {
  return $(id)?.value?.trim() || null;
}

async function startRun(event) {
  event.preventDefault();
  if ($("#run-submit").disabled) {
    $("#run-form-message").textContent = $("#capability-note").textContent;
    return;
  }
  const mode = state.selectedMode;
  const source = $("#source-type").value;
  const payload = {
    input_mode: mode,
    source,
    robot: $("#robot-select").value,
    task: $("#task-select").value,
    side: $("#side-select").value,
    max_sim_s: Number($("#max-sim-s").value),
    success_hold_ms: Number($("#success-hold-ms").value),
    visualize: Boolean($("#visualize").checked),
  };
  if (mode === "visionpro") {
    if (source === "recording") payload.recording_id = fieldValue("#recording-id");
    else payload.vr_ip = fieldValue("#vr-ip");
  } else if (mode === "mediapipe") {
    if (source === "recording") payload.recording_id = fieldValue("#recording-id");
    else payload.camera_index = Number($("#camera-index").value || 0);
  } else {
    if (source === "recording") {
      payload.ffg_left_recording_id = fieldValue("#ffg-left-recording");
      payload.ffg_right_recording_id = fieldValue("#ffg-right-recording");
    } else {
      payload.ffg_left_port = fieldValue("#ffg-left-port");
      payload.ffg_right_port = fieldValue("#ffg-right-port");
      payload.ta_mode = $("#ta-mode")?.value || "off";
      if (payload.ta_mode === "live") {
        payload.ta_can_interface = fieldValue("#ta-can-interface");
        payload.ta_can_channel = fieldValue("#ta-can-channel");
      }
      payload.ta_map_id = fieldValue("#ta-map");
    }
    payload.ffg_left_calibration_id = fieldValue("#ffg-left-calibration");
    payload.ffg_right_calibration_id = fieldValue("#ffg-right-calibration");
    payload.ffg_left_mapping_id = fieldValue("#ffg-left-mapping");
    payload.ffg_right_mapping_id = fieldValue("#ffg-right-mapping");
    if (source === "recording") {
      payload.ta_replay_id = fieldValue("#ta-replay");
      payload.ta_mode = payload.ta_replay_id ? "recording" : "off";
      payload.ta_map_id = fieldValue("#ta-map");
    }
  }
  const message = $("#run-form-message");
  message.classList.remove("warn");
  message.textContent = "正在提交实验…";
  try {
    const run = await loadJSON("/api/runs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    state.currentRun = run;
    renderRun(run);
    beginPolling(run.id);
    message.textContent = "";
  } catch (error) {
    message.textContent = `无法启动：${error.message}`;
    message.classList.add("warn");
  }
}

function beginPolling(id) {
  if (state.pollTimer) clearInterval(state.pollTimer);
  state.pollTimer = setInterval(async () => {
    try {
      const run = await loadJSON(`/api/runs/${encodeURIComponent(id)}`);
      state.currentRun = run;
      renderRun(run);
      if (!["queued", "running", "cancelling"].includes(run.status)) {
        clearInterval(state.pollTimer);
        state.pollTimer = null;
        loadHistory();
      }
    } catch (error) {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
    }
  }, 1200);
}

async function cancelRun() {
  if (!state.currentRun?.id) return;
  try {
    const run = await loadJSON(`/api/runs/${encodeURIComponent(state.currentRun.id)}/cancel`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
    });
    state.currentRun = run;
    renderRun(run);
  } catch (error) {
    $("#run-form-message").textContent = `停止失败：${error.message}`;
  }
}

function statusLabel(status) {
  return ({
    queued: "排队", running: "运行中", cancelling: "停止中", cancelled: "已取消",
    completed: "已完成", failed: "失败", interrupted: "已中断",
  }[status] || status);
}

function renderRun(run) {
  const request = run.request || {};
  $("#run-title").textContent = run.id ? `Run ${run.id}` : "尚未启动实验";
  const status = $("#run-status");
  status.textContent = run.stage || statusLabel(run.status);
  status.className = `status-pill ${run.status || "idle"}`;
  $("#run-input").textContent = request.input_mode || "—";
  $("#run-robot").textContent = request.robot || "—";
  $("#run-task").textContent = request.task || "—";
  $("#run-elapsed").textContent = run.elapsed_s == null ? "—" : `${run.elapsed_s.toFixed(1)} s`;
  const active = ["queued", "running", "cancelling"].includes(run.status);
  $("#run-submit").disabled = active;
  $("#run-cancel").disabled = !active;
  const result = run.result;
  if (result) {
    $("#run-result").innerHTML = `
      <div class="result-head"><b>${result.success ? "成功" : "未成功"}</b><span>${result.success_rate != null ? Math.round(result.success_rate * 100) : 0}%</span></div>
      <p>完成时间：${result.completion_time_s == null ? "—" : `${result.completion_time_s} s`} · 仿真时间：${result.sim_time_s == null ? "—" : `${result.sim_time_s} s`}</p>
      <a class="text-link" href="${escapeHTML(run.result_url || "#")}" target="_blank" rel="noreferrer">查看结果 JSON ↗</a>`;
  } else if (run.error) {
    $("#run-result").innerHTML = `<p class="warn">${escapeHTML(run.error)}</p>`;
  } else {
    $("#run-result").innerHTML = `<p>${active ? "仿真正在运行，结果将在结束后显示。" : "运行结果将在实验结束后显示。"}</p>`;
  }
  $("#run-log").textContent = `${run.log_tail?.join("\n") || "等待运行日志…"}\n`;
  if (run.log_url) $("#run-log").scrollTop = $("#run-log").scrollHeight;
}

async function loadHistory() {
  try {
    const data = await loadJSON("/api/runs");
    const runs = data.runs || [];
    $("#run-history").innerHTML = runs.length ? runs.map((run) => `
      <article class="history-row">
        <span class="status-pill ${run.status}">${escapeHTML(statusLabel(run.status))}</span>
        <div><b>${escapeHTML(run.request?.task || "—")}</b><span>${escapeHTML(run.request?.robot || "—")} · ${escapeHTML(run.request?.input_mode || "—")}</span></div>
        <div><b>${run.result?.success ? "成功" : run.result ? "失败" : "—"}</b><span>${run.result?.completion_time_s == null ? "—" : `${run.result.completion_time_s} s`}</span></div>
        <time>${isoTime(run.created_at)}</time>
      </article>`).join("") : `<p class="empty">还没有运行记录。</p>`;
  } catch (error) {
    $("#run-history").innerHTML = `<p class="empty">运行记录加载失败：${escapeHTML(error.message)}</p>`;
  }
}

async function init() {
  try {
    let tasks;
    let robots;
    let results;
    let inputs;
    try {
      [tasks, robots, results, inputs] = await Promise.all([
        loadJSON("/api/tasks"),
        loadJSON("/api/robots"),
        loadJSON("/api/results"),
        loadJSON("/api/inputs"),
      ]);
    } catch (apiError) {
      state.staticMode = true;
      const embedded = window.DEXBENCH_DATA || {};
      tasks = embedded.tasks;
      robots = embedded.robots;
      results = embedded.results;
      if (!Array.isArray(tasks) || !Array.isArray(robots) || !results) {
        throw new Error("静态数据未生成，请运行 build_static.py");
      }
      inputs = {
        modes: [
          { id: "mediapipe", label: "MediaPipe", description: "单目 RGB + MediaPipe Pose/Hands", live: false, reasons: ["本地运行服务未启动"], recordings: [] },
          { id: "visionpro", label: "Vision Pro", description: "Apple Vision Pro 手腕与手部追踪", live: false, reasons: ["本地运行服务未启动"], recordings: [] },
          { id: "ffg", label: "FFG + LTA", description: "Linker FFG 数据手套与上肢外骨骼", live: false, reasons: ["本地运行服务未启动"], recordings: [] },
        ],
      };
      $("#run-form-message").textContent = "当前为静态展示模式。启动 server.py 后可进行交互实验。";
    }
    state.tasks = tasks;
    state.robots = robots;
    state.results = results;
    state.inputs = inputs;
    const available = inputs.modes.find((mode) => mode.recordings?.length) || inputs.modes[0];
    state.selectedMode = available?.id || "visionpro";
    renderTasks();
    renderRobots();
    renderOverall();
    renderPerTask();
    bindFilters();
    configureRunForm();
    if (state.staticMode) {
      $("#run-history").innerHTML = `<p class="empty">启动本地服务后可查看实验记录。</p>`;
    } else {
      loadHistory();
    }
    $("#modal-close").addEventListener("click", closeModal);
    $("#task-modal").addEventListener("click", (event) => {
      if (event.target.id === "task-modal") closeModal();
    });
    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape") closeModal();
    });
  } catch (error) {
    console.error(error);
    $("#task-grid").innerHTML = `<p class="empty">数据加载失败：${escapeHTML(error.message)}。请通过 <code>python server.py</code> 打开。</p>`;
  }
}

init();
