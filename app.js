const sections = {
  overview: {
    title: "Overview",
    subtitle: "System health and live litter metrics",
  },
  live: {
    title: "Live Detection",
    subtitle: "Real-time AI camera stream with bounding boxes",
  },
  events: {
    title: "Detection Events",
    subtitle: "Confirmed litter events with snapshots",
  },
  analytics: {
    title: "Analytics",
    subtitle: "Campus litter trends and patterns",
  },
  settings: {
    title: "Settings",
    subtitle: "Camera, zone, and detection configuration",
  },
};

let refreshTimer = null;

function $(sel) {
  return document.querySelector(sel);
}
function $all(sel) {
  return document.querySelectorAll(sel);
}

async function api(path, options = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || "Request failed");
  }
  return res.json();
}

function setActiveSection(name) {
  $all(".nav-btn").forEach((btn) =>
    btn.classList.toggle("active", btn.dataset.section === name),
  );
  $all(".section").forEach((sec) =>
    sec.classList.toggle("active", sec.id === `section-${name}`),
  );
  $("#page-title").textContent = sections[name].title;
  $("#page-subtitle").textContent = sections[name].subtitle;
  if (name === "analytics") loadAnalytics();
  if (name === "events") loadEvents();
}

function statusClass(status) {
  if (!status) return "";
  const s = status.toLowerCase();
  if (s.includes("error") || s.includes("fail")) return "error";
  if (s.includes("init") || s.includes("stop")) return "warn";
  return "";
}

async function refreshOverview() {
  try {
    const [status, stats] = await Promise.all([
      api("/api/status"),
      api("/api/stats"),
    ]);

    $("#system-pill").textContent = `System: ${status.system}`;
    $("#zone-pill").textContent = `Zone: ${status.zone}`;

    const cam = $("#stat-camera");
    cam.textContent = status.camera;
    cam.className = `value status-dot ${statusClass(status.camera)}`;

    const ai = $("#stat-ai");
    ai.textContent = status.ai;
    ai.className = `value status-dot ${statusClass(status.ai)}`;

    $("#stat-visible").textContent = status.current_litter_count ?? 0;
    $("#stat-today").textContent = stats.today ?? 0;
    $("#stat-week").textContent = stats.week ?? 0;
    $("#stat-common").textContent = stats.most_common_type || "—";
    $("#stat-fps").textContent = status.fps ?? 0;
    $("#stat-inference").textContent = `${status.inference_ms ?? 0} ms`;

    $("#live-fps").textContent = `FPS: ${status.fps ?? 0}`;
    $("#live-inference").textContent =
      `Inference: ${status.inference_ms ?? 0} ms`;
    $("#live-count").textContent =
      `Litter: ${status.current_litter_count ?? 0}`;

    const banner = $("#error-banner");
    if (status.last_error) {
      banner.hidden = false;
      $("#error-text").textContent = status.last_error;
    } else {
      banner.hidden = true;
    }

    const badge = document.querySelector(".badge.prototype");
    if (badge) {
      badge.textContent =
        status.detection_mode === "custom_litter"
          ? "Custom Litter Model"
          : "Prototype — COCO Generic Detection";
    }
  } catch (err) {
    $("#error-banner").hidden = false;
    $("#error-text").textContent = err.message;
  }
}

function snapshotUrl(path) {
  if (!path) return null;
  const filename = path.split("/").pop();
  return `/snapshots/${filename}`;
}

async function loadEvents() {
  const tbody = $("#events-body");
  tbody.innerHTML = `<tr><td colspan="6" class="muted">Loading...</td></tr>`;
  try {
    const events = await api("/api/events?limit=100");
    if (!events.length) {
      tbody.innerHTML = `<tr><td colspan="6" class="muted">No detection events yet. Show a bottle or cup to the camera.</td></tr>`;
      return;
    }
    tbody.innerHTML = events
      .map((e) => {
        const snap = snapshotUrl(e.snapshot_path);
        return `<tr>
        <td>${e.timestamp.replace("T", " ")}</td>
        <td>${e.zone}</td>
        <td>${e.object_type}</td>
        <td>${(e.confidence * 100).toFixed(1)}%</td>
        <td>${snap ? `<img class="thumb" src="${snap}" alt="snapshot">` : "—"}</td>
        <td>
          <select class="status-select" data-id="${e.id}">
            ${["NEW", "REVIEWED", "CLEANED", "FALSE_POSITIVE"]
              .map(
                (s) =>
                  `<option value="${s}" ${s === e.status ? "selected" : ""}>${s}</option>`,
              )
              .join("")}
          </select>
        </td>
      </tr>`;
      })
      .join("");

    tbody.querySelectorAll(".status-select").forEach((sel) => {
      sel.addEventListener("change", async () => {
        try {
          await api(`/api/events/${sel.dataset.id}/status`, {
            method: "POST",
            body: JSON.stringify({ status: sel.value }),
          });
        } catch (err) {
          alert(err.message);
        }
      });
    });
  } catch (err) {
    tbody.innerHTML = `<tr><td colspan="6" class="muted">${err.message}</td></tr>`;
  }
}

function renderBarChart(containerId, items) {
  const el = document.getElementById(containerId);
  if (!items || !items.length) {
    el.innerHTML = `<div class="empty-chart">No data yet</div>`;
    return;
  }
  const max = Math.max(...items.map((i) => i.count), 1);
  el.innerHTML = items
    .map((item) => {
      const pct = Math.round((item.count / max) * 100);
      return `<div class="bar-row">
      <span>${item.label}</span>
      <div class="bar-track"><div class="bar-fill" style="width:${pct}%"></div></div>
      <strong>${item.count}</strong>
    </div>`;
    })
    .join("");
}

async function loadAnalytics() {
  try {
    const stats = await api("/api/stats");
    $("#analytics-total").textContent = stats.total ?? 0;
    renderBarChart("chart-day", stats.by_day || []);
    renderBarChart("chart-type", stats.by_type || []);
    renderBarChart("chart-zone", stats.by_zone || []);
    renderBarChart("chart-hour", stats.by_hour || []);
  } catch (err) {
    ["chart-day", "chart-type", "chart-zone", "chart-hour"].forEach((id) => {
      document.getElementById(id).innerHTML =
        `<div class="empty-chart">${err.message}</div>`;
    });
  }
}

async function loadSettingsForm() {
  const [settings, zones] = await Promise.all([
    api("/api/settings"),
    api("/api/zones"),
  ]);

  const zoneSelect = $("#zone-select");
  zoneSelect.innerHTML = zones
    .map(
      (z) =>
        `<option value="${z}" ${z === settings.zone_name ? "selected" : ""}>${z}</option>`,
    )
    .join("");

  const form = $("#settings-form");
  Object.entries(settings).forEach(([key, value]) => {
    const input = form.elements.namedItem(key);
    if (input && key !== "demo_mode") input.value = value;
  });
}

async function saveSettings(ev) {
  ev.preventDefault();
  const form = ev.target;
  const data = Object.fromEntries(new FormData(form).entries());

  const numericFields = [
    "camera_index",
    "confidence_threshold",
    "min_consecutive_frames",
    "event_cooldown_seconds",
    "process_every_n_frames",
    "camera_width",
    "camera_height",
    "inference_size",
  ];
  numericFields.forEach((f) => {
    if (data[f] !== undefined && data[f] !== "") data[f] = Number(data[f]);
  });

  try {
    await api("/api/settings", { method: "POST", body: JSON.stringify(data) });
    $("#settings-msg").textContent = "Settings saved.";
    refreshOverview();
  } catch (err) {
    $("#settings-msg").textContent = err.message;
  }
}

function initNav() {
  $all(".nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => setActiveSection(btn.dataset.section));
  });
  $("#refresh-events").addEventListener("click", loadEvents);
  $("#settings-form").addEventListener("submit", saveSettings);
}

function startPolling() {
  refreshOverview();
  refreshTimer = setInterval(refreshOverview, 2000);
}

document.addEventListener("DOMContentLoaded", async () => {
  initNav();
  try {
    await loadSettingsForm();
  } catch (err) {
    $("#settings-msg").textContent = err.message;
  }
  startPolling();
});
