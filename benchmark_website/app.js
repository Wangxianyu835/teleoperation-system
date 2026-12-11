const state = {
  tasks: [],
  robots: [],
  results: null,
  filter: "suite",
};

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

async function loadJSON(path) {
  const res = await fetch(path, { cache: "no-store" });
  if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
  return res.json();
}

function escapeHTML(value) {
  return String(value ?? "").replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[ch]));
}

function taskCard(task) {
  const hasImage = Boolean(task.image);
  const thumb = hasImage
    ? `<div class="task-thumb"><img src="${escapeHTML(task.image)}" alt="${escapeHTML(task.name)} simulation" loading="lazy"></div>`
    : `<div class="task-thumb placeholder"><b>${String(task.id).padStart(2, "0")}</b></div>`;
  const suiteBadge = task.suite ? `<span class="badge suite">Suite ${String(task.suite).padStart(2, "0")}</span>` : "";
  return `
    <button class="task-card" data-task-id="${task.id}" type="button" aria-label="Open ${escapeHTML(task.name)}">
      ${thumb}
      <div class="task-body">
        <div class="task-meta"><span class="badge level">L${task.level}</span>${suiteBadge}</div>
        <h3>${escapeHTML(task.name)}</h3>
        <p>${escapeHTML(task.cn)} · ${escapeHTML(task.level_name.split("·")[1].trim())}</p>
      </div>
      <span class="task-arrow" aria-hidden="true">↗</span>
    </button>`;
}

function renderTasks() {
  const grid = $("#task-grid");
  const list = state.tasks.filter((task) => {
    if (state.filter === "all") return true;
    if (state.filter === "suite") return Boolean(task.suite);
    return String(task.level) === String(state.filter);
  });
  grid.innerHTML = list.length
    ? list.map(taskCard).join("")
    : `<p class="empty">这个筛选下还没有任务。</p>`;
  $$(".task-card", grid).forEach((card) => {
    card.addEventListener("click", () => openTask(Number(card.dataset.taskId)));
  });
}

function renderRobots() {
  $("#robot-grid").innerHTML = state.robots.map((robot) => `
    <article class="robot-card">
      <img src="${escapeHTML(robot.image)}" alt="${escapeHTML(robot.name)}" loading="lazy">
      <div class="robot-body">
        <div class="tag">${escapeHTML(robot.class)}</div>
        <h3>${escapeHTML(robot.name)}</h3>
        <p>${escapeHTML(robot.hand)} · ${escapeHTML(robot.note)}</p>
        <div class="specs">
          <div><b>${robot.action_dim}</b><span>action dims</span></div>
          <div><b>${robot.hand_dof}</b><span>hand DOF</span></div>
          <div><b>7</b><span>arm DOF / side</span></div>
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
  const body = $("#per-task-body");
  body.innerHTML = rows.map((row) => {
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
  const media = task.image
    ? `<img src="${escapeHTML(task.image)}" alt="${escapeHTML(task.name)}">`
    : `<div class="task-thumb placeholder" style="height:100%;min-height:320px"><b>${String(task.id).padStart(2, "0")}</b></div>`;
  const resultRows = result
    ? ["MediaPipe", "Vision Pro", "FFG + LTA"].map((name) => {
        const item = result[name];
        return `<div><span>${name}</span><b>${item.success}% · ${item.time == null ? "—" : item.time + " s"}</b></div>`;
      }).join("")
    : `<div><span>Evaluation</span><b>Not in the current 10-task suite</b></div>`;
  $("#modal-body").innerHTML = `
    <div class="modal-inner">
      <div class="modal-media">${media}</div>
      <div class="modal-copy">
        <div class="task-meta"><span class="badge level">Level ${task.level}</span>${task.suite ? `<span class="badge suite">Suite ${String(task.suite).padStart(2, "0")}</span>` : ""}</div>
        <h3>${escapeHTML(task.name)}</h3>
        <p class="sub">${escapeHTML(task.cn)} · ${escapeHTML(task.level_name)}</p>
        <p>${escapeHTML(task.description)}</p>
        <p><b>Success predicate.</b> ${escapeHTML(task.criteria)}</p>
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

async function init() {
  try {
    const [tasks, robots, results] = await Promise.all([
      loadJSON("data/tasks.json"),
      loadJSON("data/robots.json"),
      loadJSON("data/results.json"),
    ]);
    state.tasks = tasks;
    state.robots = robots;
    state.results = results;
    renderTasks();
    renderRobots();
    renderOverall();
    renderPerTask();
    bindFilters();
    $("#modal-close").addEventListener("click", closeModal);
    $("#task-modal").addEventListener("click", (event) => {
      if (event.target.id === "task-modal") closeModal();
    });
    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape") closeModal();
    });
  } catch (error) {
    console.error(error);
    $("#task-grid").innerHTML = `<p class="empty">数据加载失败：${escapeHTML(error.message)}。请通过 <code>python server.py</code> 打开，不要直接双击 index.html。</p>`;
  }
}

init();
