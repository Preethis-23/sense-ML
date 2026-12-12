// SenseML — Interactive Learning Mode & Professional AutoML Controller
const API_BASE = window.location.pathname.startsWith("/workspace")
  ? "/api/v1"
  : (window.location.hostname === "localhost" || window.location.hostname === "127.0.0.1"
    ? "http://localhost:8001/api/v1"
    : "/api/v1");

let currentDatasetId = null;
let currentJobId = null;
let currentBestModelId = null;

let all20Algorithms = [];
let activeAlgoFilter = "all";
let activeAlgoSort = "rank";
let lastLeaderboardModels = [];
let lastLeaderboardTaskType = "classification";
let selectedAlgoObj = {
  name: "Logistic Regression",
  category: "classification",
  summary: "Models class probability using a smooth Sigmoid curve.",
};
let activeProblemType = "classification";
let selectedFeatures = [];
let learnParams = {};
let lastLearnResult = null;
let lastProfileData = null;
let lastQualityData = null;
let lastDatasetMeta = null;
let viewDim = "2d"; // '2d' | '3d'
let canvasTool = "test"; // 'test' | 'drag'
let queryPoint = null;
let customPoints = null;
let draggedPtIdx = -1;
let stepIdx = -1; // -1 means final converged state

const ALGO_CHALLENGES = {
  "Logistic Regression": "Click anywhere on the 2D chart to drop a test point, then slide Decision Threshold from 0.5 to 0.8 and watch the boundary shift!",
  "Decision Tree": "Slide Max Tree Depth from 2 up to 10. Watch Train Accuracy hit ~99% while Test Accuracy drops — that's Overfitting!",
  "KNN": "Click on the 2D chart to drop a query point and see the K nearest neighbor rays. Change K from 1 to 15!",
  "SVM": "Switch Kernel between RBF (curved) and LINEAR (straight), or lower C to widen the margin!",
  "Linear Regression": "Switch to 'Drag Outlier' mode and pull one dot far away — watch the regression line tilt!",
  "KMeans": "Click 'Step' above to watch centroids move step-by-step from random positions to final clusters!",
  "DBSCAN": "Lower Epsilon (Radius) to 0.25 and watch sparse points turn grey (Noise = -1)!",
};

const PARAM_SPECS = {
  logistic: [
    { key: "threshold", label: "Decision Threshold", min: 0.1, max: 0.9, step: 0.05, def: 0.5 },
    { key: "C", label: "Inverse Reg (C)", min: 0.1, max: 5.0, step: 0.1, def: 1.0 },
    { key: "train_split", label: "Train Split", min: 0.5, max: 0.9, step: 0.05, def: 0.8 },
  ],
  tree: [
    { key: "max_depth", label: "Max Tree Depth", min: 1, max: 10, step: 1, def: 4 },
    { key: "train_split", label: "Train Split", min: 0.5, max: 0.9, step: 0.05, def: 0.8 },
  ],
  ensemble: [
    { key: "n_estimators", label: "Trees (Estimators)", min: 10, max: 120, step: 10, def: 50 },
    { key: "max_depth", label: "Max Depth", min: 1, max: 10, step: 1, def: 4 },
    { key: "train_split", label: "Train Split", min: 0.5, max: 0.9, step: 0.05, def: 0.8 },
  ],
  boosting: [
    { key: "n_estimators", label: "Boosting Stages", min: 10, max: 120, step: 10, def: 50 },
    { key: "learning_rate", label: "Learning Rate", min: 0.02, max: 0.5, step: 0.02, def: 0.1 },
    { key: "max_depth", label: "Max Depth", min: 1, max: 8, step: 1, def: 3 },
  ],
  svm: [
    { key: "C", label: "Margin Penalty (C)", min: 0.1, max: 5.0, step: 0.1, def: 1.0 },
    { key: "kernel", label: "Kernel", type: "select", options: ["rbf", "linear"], def: "rbf" },
    { key: "train_split", label: "Train Split", min: 0.5, max: 0.9, step: 0.05, def: 0.8 },
  ],
  knn: [
    { key: "n_neighbors", label: "Neighbors (K)", min: 1, max: 15, step: 1, def: 5 },
    { key: "train_split", label: "Train Split", min: 0.5, max: 0.9, step: 0.05, def: 0.8 },
  ],
  pure_linear: [
    { key: "train_split", label: "Train Split", min: 0.5, max: 0.9, step: 0.05, def: 0.8 },
  ],
  linear_reg: [
    { key: "alpha", label: "Regularization (Alpha)", min: 0.1, max: 10.0, step: 0.5, def: 1.0 },
    { key: "train_split", label: "Train Split", min: 0.5, max: 0.9, step: 0.05, def: 0.8 },
  ],
  kmeans: [
    { key: "n_clusters", label: "Clusters (K)", min: 2, max: 8, step: 1, def: 3 },
  ],
  dbscan: [
    { key: "eps", label: "Epsilon (Radius)", min: 0.15, max: 2.0, step: 0.05, def: 0.5 },
    { key: "min_samples", label: "Min Samples", min: 2, max: 12, step: 1, def: 5 },
  ],
};

function getParamSpecForAlgo(name) {
  const low = name.toLowerCase();
  if (low.includes("logistic")) return PARAM_SPECS.logistic;
  if (low.includes("decision tree")) return PARAM_SPECS.tree;
  if (low.includes("random forest") || low.includes("extra trees")) return PARAM_SPECS.ensemble;
  if (low.includes("boosting") || low.includes("xgboost") || low.includes("lightgbm")) return PARAM_SPECS.boosting;
  if (low.includes("svm")) return PARAM_SPECS.svm;
  if (low.includes("knn")) return PARAM_SPECS.knn;
  if (low.includes("ridge") || low.includes("lasso")) return PARAM_SPECS.linear_reg;
  if (low.includes("linear")) return PARAM_SPECS.pure_linear;
  if (low.includes("dbscan")) return PARAM_SPECS.dbscan;
  if (low.includes("kmeans") || low.includes("agglomerative")) return PARAM_SPECS.kmeans;
  return PARAM_SPECS.tree;
}

// 3D Interactive Camera State
const cam3D = { yaw: 0.62, pitch: 0.34, zoom: 1.0, autoOrbit: true, time: 0, dragging: false, lastX: 0, lastY: 0 };

document.addEventListener("DOMContentLoaded", () => {
  setupCornerStyleDots();
  setupUpload();
  setupProblemTypeButtons();
  setupAlgoFilters();
  setup3DCanvasControls();
  resizeLearnCanvas();
  window.addEventListener("resize", resizeLearnCanvas);
  checkBackendConnection();
  loadDatasets();
  loadTutorKey();
  initCustomSelects();
  requestAnimationFrame(loop3D);
});

function setup3DCanvasControls() {
  ["learn-canvas", "learn-diagram-canvas"].forEach((id) => {
    const c = document.getElementById(id);
    if (!c) return;
    c.addEventListener("mousedown", (e) => {
      if (viewDim === "2d" && id === "learn-canvas") {
        handle2DMouseDown(e, c);
        return;
      }
      cam3D.dragging = true;
      cam3D.lastX = e.clientX;
      cam3D.lastY = e.clientY;
    });
    c.addEventListener("wheel", (e) => {
      if (viewDim !== "3d") return;
      e.preventDefault();
      cam3D.zoom = Math.max(0.55, Math.min(1.85, cam3D.zoom - e.deltaY * 0.001));
    }, { passive: false });
  });
  window.addEventListener("mousemove", (e) => {
    if (viewDim === "2d" && draggedPtIdx >= 0) {
      handle2DMouseMove(e);
      return;
    }
    if (!cam3D.dragging) return;
    const dx = e.clientX - cam3D.lastX;
    const dy = e.clientY - cam3D.lastY;
    cam3D.lastX = e.clientX;
    cam3D.lastY = e.clientY;
    cam3D.yaw += dx * 0.008;
    cam3D.pitch = Math.max(-1.2, Math.min(1.2, cam3D.pitch + dy * 0.008));
  });
  window.addEventListener("mouseup", () => {
    cam3D.dragging = false;
    if (draggedPtIdx >= 0) {
      draggedPtIdx = -1;
      runRealLearningExperiment();
    }
  });
}

function setViewDim(dim) {
  viewDim = dim;
  const is3D = dim === "3d";
  document.getElementById("btn-dim-2d").classList.toggle("aura-primary-btn", !is3D);
  document.getElementById("btn-dim-2d").classList.toggle("aura-muted", is3D);
  document.getElementById("btn-dim-3d").classList.toggle("aura-primary-btn", is3D);
  document.getElementById("btn-dim-3d").classList.toggle("aura-muted", !is3D);

  document.getElementById("toggle-orbit-btn").classList.toggle("hidden", !is3D);
  document.getElementById("reset-3d-btn").classList.toggle("hidden", !is3D);
  document.getElementById("learn-drag-hint").classList.toggle("hidden", !is3D);
  document.getElementById("hands-on-toolbar").classList.toggle("hidden", is3D);

  if (lastLearnResult) {
    if (!is3D) {
      draw2DAlgorithmDiagram(lastLearnResult);
      draw2DDataSpace(lastLearnResult, document.getElementById("learn-canvas"));
    }
  }
}

function setCanvasTool(tool) {
  canvasTool = tool;
  document.getElementById("tool-test-btn").classList.toggle("aura-primary-btn", tool === "test");
  document.getElementById("tool-test-btn").classList.toggle("aura-card-alt", tool !== "test");
  document.getElementById("tool-drag-btn").classList.toggle("aura-primary-btn", tool === "drag");
  document.getElementById("tool-drag-btn").classList.toggle("aura-card-alt", tool !== "drag");
}

function nextTrainStep() {
  if (!lastLearnResult) return;
  const hist = lastLearnResult.step_history || [];
  if (!hist.length) {
    showToast("Step-by-step iterations are available for K-Means clustering.");
    return;
  }
  stepIdx = stepIdx >= hist.length - 1 ? -1 : stepIdx + 1;
  document.getElementById("step-btn").textContent = stepIdx === -1 ? "▶ Step (Final)" : `▶ Step (${stepIdx + 1}/${hist.length})`;
  draw2DDataSpace(lastLearnResult, document.getElementById("learn-canvas"));
}

function canvasToDataCoords(e, c, data) {
  const rect = c.getBoundingClientRect();
  const px = e.clientX - rect.left;
  const py = e.clientY - rect.top;
  const w = c.width, h = c.height;
  if (data.mode === "classification" && data.bounds) {
    const { x_min, x_max, y_min, y_max } = data.bounds;
    return [
      x_min + (px / w) * (x_max - x_min),
      y_min + ((h - py) / h) * (y_max - y_min),
    ];
  } else if (data.mode === "regression") {
    const pts = data.points || [];
    const xs = pts.map((p) => p.x);
    const ys = pts.flatMap((p) => [p.y_actual, p.y_pred]);
    const minX = Math.min(...xs), maxX = Math.max(...xs) || minX + 1;
    const minY = Math.min(...ys), maxY = Math.max(...ys) || minY + 1;
    return [
      minX + ((px - 36) / Math.max(1, w - 72)) * (maxX - minX),
      minY + ((h - 32 - py) / Math.max(1, h - 64)) * (maxY - minY),
    ];
  } else {
    const pts = data.points || [];
    const xs = pts.map((p) => p.x), ys = pts.map((p) => p.y);
    const minX = Math.min(...xs) - 0.4, maxX = Math.max(...xs) + 0.4;
    const minY = Math.min(...ys) - 0.4, maxY = Math.max(...ys) + 0.4;
    return [
      minX + (px / w) * (maxX - minX),
      minY + ((h - py) / h) * (maxY - minY),
    ];
  }
}

function handle2DMouseDown(e, c) {
  if (!lastLearnResult) return;
  const [dx, dy] = canvasToDataCoords(e, c, lastLearnResult);
  if (canvasTool === "test") {
    queryPoint = [dx, dy];
    runRealLearningExperiment();
  } else {
    // Find nearest point to drag as outlier
    const pts = lastLearnResult.points || [];
    let bestI = -1, bestD = 999;
    pts.forEach((p, i) => {
      const px = p.x2d ?? p.x;
      const py = lastLearnResult.mode === "regression" ? p.y_actual : (p.y2d ?? p.y);
      const d = Math.hypot(px - dx, py - dy);
      if (d < bestD) { bestD = d; bestI = i; }
    });
    if (bestI >= 0) {
      draggedPtIdx = bestI;
      if (!customPoints) customPoints = JSON.parse(JSON.stringify(pts));
    }
  }
}

function handle2DMouseMove(e) {
  const c = document.getElementById("learn-canvas");
  if (!c || !lastLearnResult || draggedPtIdx < 0 || !customPoints) return;
  const [dx, dy] = canvasToDataCoords(e, c, lastLearnResult);
  const pt = customPoints[draggedPtIdx];
  if (lastLearnResult.mode === "classification") {
    pt.x2d = dx; pt.y2d = dy; pt.x = dx; pt.y = dy;
  } else if (lastLearnResult.mode === "regression") {
    pt.x = dx; pt.y_actual = dy;
  } else {
    pt.x = dx; pt.y = dy;
  }
  lastLearnResult.points = customPoints;
  draw2DDataSpace(lastLearnResult, c);
}

function toggleAutoOrbit() {
  cam3D.autoOrbit = !cam3D.autoOrbit;
  document.getElementById("orbit-btn-label").textContent = cam3D.autoOrbit ? "3D ORBIT: ON" : "3D ORBIT: OFF";
}

function reset3DCamera() {
  cam3D.yaw = 0.62;
  cam3D.pitch = 0.34;
  cam3D.zoom = 1.0;
}

function project3D(x, y, z, w, h) {
  const cy = Math.cos(cam3D.yaw), sy = Math.sin(cam3D.yaw);
  const cp = Math.cos(cam3D.pitch), sp = Math.sin(cam3D.pitch);
  // Rotate around Y (yaw)
  const x1 = x * cy - z * sy;
  const z1 = x * sy + z * cy;
  // Rotate around X (pitch)
  const y2 = y * cp - z1 * sp;
  const z2 = y * sp + z1 * cp;
  const dist = 4.2 / cam3D.zoom;
  const persp = 360 / Math.max(0.6, dist + z2);
  return { sx: w * 0.5 + x1 * persp, sy: h * 0.5 - y2 * persp, depth: z2, scale: persp / 95 };
}

function draw3DOrb(ctx, sx, sy, r, color, ringColor = null) {
  const rad = Math.max(2.2, r);
  const g = ctx.createRadialGradient(sx - rad * 0.3, sy - rad * 0.3, rad * 0.1, sx, sy, rad);
  g.addColorStop(0, "#FFFFFF");
  g.addColorStop(0.35, color);
  g.addColorStop(1, "rgba(11,15,17,0.85)");
  ctx.beginPath();
  ctx.arc(sx, sy, rad, 0, Math.PI * 2);
  ctx.fillStyle = g;
  ctx.fill();
  if (ringColor) {
    ctx.beginPath();
    ctx.arc(sx, sy, rad + 3, 0, Math.PI * 2);
    ctx.strokeStyle = ringColor;
    ctx.lineWidth = 1.6;
    ctx.stroke();
  }
}

// --- Mode Switcher (Learning Mode vs Professional Mode) ---
function switchAppMode(mode) {
  const isLearn = mode === "learning";
  document.getElementById("learning-mode-container").classList.toggle("hidden", !isLearn);
  document.getElementById("professional-mode-container").classList.toggle("hidden", isLearn);

  const lBtn = document.getElementById("mode-learning-btn");
  const pBtn = document.getElementById("mode-pro-btn");
  lBtn.classList.toggle("aura-primary-btn", isLearn);
  lBtn.classList.toggle("aura-muted", !isLearn);
  pBtn.classList.toggle("aura-primary-btn", !isLearn);
  pBtn.classList.toggle("aura-muted", isLearn);

  if (isLearn) {
    setTimeout(() => {
      resizeLearnCanvas();
      if (lastLearnResult) drawLearnCanvas(lastLearnResult);
    }, 60);
  }
}

// --- Data Health Detail Modal ---
function openHealthDetailModal() {
  if (!lastDatasetMeta || !lastQualityData || !lastProfileData) {
    return showToast("Load or upload a dataset first.");
  }
  const modal = document.getElementById("healthDetailModal");
  modal?.classList.remove("hidden");

  const dims = lastProfileData.dimensions || {};
  const cols = lastProfileData.column_summaries || {};
  const corr = lastProfileData.correlation_matrix || {};
  const target = lastDatasetMeta.target_column;
  const score = Math.round(lastQualityData.quality_score || 0);

  const sub = document.getElementById("healthModalSubtitle");
  if (sub) sub.textContent = `${lastDatasetMeta.filename} · ${dims.rows ?? lastDatasetMeta.row_count ?? 0} rows × ${dims.columns ?? lastDatasetMeta.column_count ?? 0} columns`;

  const dupRows = dims.duplicate_rows ?? 0;
  const missingCells = dims.missing_cells ?? 0;
  const missingPct = dims.missing_pct != null ? `${Number(dims.missing_pct).toFixed(1)}%` : "0%";

  const kpis = document.getElementById("healthModalKpis");
  if (kpis) {
    kpis.innerHTML = `
      <div class="rounded-2xl bg-[var(--card)] p-4">
        <span class="font-head text-xs font-bold text-[var(--muted)] uppercase">Health Score</span>
        <p class="font-head text-2xl font-extrabold text-[var(--deep)] mt-1">${score} / 100</p>
      </div>
      <div class="rounded-2xl bg-[var(--bg)] border border-[var(--line)] p-4">
        <span class="font-head text-xs font-bold text-[var(--muted)] uppercase">Missing Values</span>
        <p class="font-head text-2xl font-extrabold mt-1">${missingCells} <span class="text-sm font-medium text-[var(--muted)]">(${missingPct})</span></p>
      </div>
      <div class="rounded-2xl bg-[var(--bg)] border border-[var(--line)] p-4">
        <span class="font-head text-xs font-bold text-[var(--muted)] uppercase">Duplicate Rows</span>
        <p class="font-head text-2xl font-extrabold mt-1">${dupRows}</p>
      </div>
      <div class="rounded-2xl bg-[var(--bg)] border border-[var(--line)] p-4">
        <span class="font-head text-xs font-bold text-[var(--muted)] uppercase">Target Column</span>
        <p class="font-head text-xl font-extrabold text-[var(--deep)] truncate mt-1">${target || "Clustering"}</p>
      </div>
    `;
  }

  // Classify columns into Strong & Ready vs Weak / Watch Out
  const strong = [];
  const watch = [];
  const targetCorr = target && corr[target] ? corr[target] : {};

  Object.entries(cols).forEach(([colName, info]) => {
    if (colName === target) return;
    const missPct = Number(info.missing_pct || 0);
    const uniq = Number(info.unique_count || 0);
    const nRows = Number(dims.rows || lastDatasetMeta.row_count || 1);
    const colType = info.inferred_type || info.dtype || "feature";
    const isId = Boolean(info.is_id_like) || colName.toLowerCase().endsWith("_id") || colName.toLowerCase() === "id" || (uniq >= nRows * 0.95 && nRows > 20 && String(colType).includes("int"));
    const isConst = Boolean(info.is_constant) || uniq <= 1;
    const cVal = targetCorr[colName] != null ? Math.abs(Number(targetCorr[colName])) : null;

    if (isId) {
      watch.push({ name: colName, badge: "ID-like", note: `Almost every row is unique (${uniq} unique). Uncheck so the model doesn't memorize IDs.` });
    } else if (isConst) {
      watch.push({ name: colName, badge: "Constant", note: "Only 1 unique value — carries zero predictive signal." });
    } else if (missPct > 25) {
      watch.push({ name: colName, badge: `${missPct.toFixed(0)}% Missing`, note: `High missing values (${info.missing_count} cells). Imputation may distort results.` });
    } else {
      const strength = cVal != null ? (cVal >= 0.4 ? "Strong signal" : cVal >= 0.15 ? "Moderate signal" : "Usable") : "Clean & ready";
      const corrText = cVal != null ? ` · |corr| = ${cVal.toFixed(2)}` : "";
      strong.push({ name: colName, badge: `${strength}${corrText}`, note: `${colType} · ${uniq} unique · ${missPct.toFixed(1)}% missing` });
    }
  });

  const strongEl = document.getElementById("healthStrongFeatures");
  if (strongEl) {
    strongEl.innerHTML = strong.length
      ? strong.map((f) => `
          <div class="rounded-xl bg-white border border-[var(--line)] p-3 flex items-center justify-between gap-3">
            <div class="min-w-0">
              <p class="font-head text-sm font-bold truncate">${f.name}</p>
              <p class="text-xs text-[var(--muted)]">${f.note}</p>
            </div>
            <span class="shrink-0 rounded-full bg-emerald-500/15 text-emerald-700 px-2.5 py-1 font-label text-[11px] font-bold">${f.badge}</span>
          </div>
        `).join("")
      : `<p class="text-xs text-[var(--muted)]">No extra clean input features detected.</p>`;
  }

  const watchEl = document.getElementById("healthWatchFeatures");
  if (watchEl) {
    watchEl.innerHTML = watch.length
      ? watch.map((f) => `
          <div class="rounded-xl bg-white border border-[var(--line)] p-3 flex items-center justify-between gap-3">
            <div class="min-w-0">
              <p class="font-head text-sm font-bold truncate">${f.name}</p>
              <p class="text-xs text-[var(--muted)]">${f.note}</p>
            </div>
            <span class="shrink-0 rounded-full bg-amber-500/15 text-amber-800 px-2.5 py-1 font-label text-[11px] font-bold">${f.badge}</span>
          </div>
        `).join("")
      : `<p class="text-xs text-emerald-700 font-medium">All input features look clean — no ID-like or constant columns detected.</p>`;
  }

  const issues = lastQualityData.issues || [];
  const issuesEl = document.getElementById("healthIssuesList");
  if (issuesEl) {
    issuesEl.innerHTML = issues.length
      ? issues.map((iss) => {
          const sev = (iss.severity || "info").toLowerCase();
          const pillCls = sev === "critical" || sev === "high" ? "bg-rose-500/15 text-rose-700" : sev === "warning" || sev === "medium" ? "bg-amber-500/15 text-amber-800" : "bg-[var(--card)] text-[var(--deep)]";
          return `
            <div class="rounded-xl bg-white border border-[var(--line)] p-3.5 flex items-start justify-between gap-3">
              <div>
                <p class="font-head text-sm font-bold">${iss.title || iss.category || "Diagnostic Note"}${iss.column ? ` (${iss.column})` : ""}</p>
                <p class="text-xs text-[var(--muted)] mt-0.5">${iss.description || iss.message || iss.recommendation || ""}</p>
              </div>
              <span class="shrink-0 rounded-full px-2.5 py-1 font-label text-[10px] font-bold uppercase ${pillCls}">${sev}</span>
            </div>
          `;
        }).join("")
      : `<div class="rounded-xl bg-white border border-[var(--line)] p-3.5 text-sm text-emerald-700 font-medium">No critical missing-value, duplicate, or data-balance issues found. Your dataset is ready for training!</div>`;
  }
}

function closeHealthDetailModal() {
  document.getElementById("healthDetailModal")?.classList.add("hidden");
}

// --- Light Blue Edition Theme, Intro Form & View Switcher ---
function setLightBlueTheme(shade) {
  const root = document.getElementById("app-root");
  if (root) root.setAttribute("data-theme", shade);
  document.querySelectorAll(".theme-btn").forEach((btn) => {
    const on = btn.dataset.themeBtn === shade;
    btn.classList.toggle("bg-white", on);
    btn.classList.toggle("shadow-sm", on);
    btn.classList.toggle("opacity-75", !on);
  });
}

function setIntroForm(form) {
  ["A", "B", "C"].forEach((f) => {
    document.getElementById(`hero-form-${f}`)?.classList.toggle("hidden", f !== form);
  });
  document.querySelectorAll(".form-btn").forEach((btn) => {
    const on = btn.dataset.formBtn === form;
    btn.classList.toggle("bg-[var(--deep)]", on);
    btn.classList.toggle("text-white", on);
    btn.classList.toggle("shadow-sm", on);
    btn.classList.toggle("opacity-75", !on);
  });
}

function toggleIntroView(target) {
  const curtain = document.getElementById("curtainOverlay");
  const applyView = () => {
    const isPlat = target === "platform";
    document.getElementById("intro-view")?.classList.toggle("hidden", isPlat);
    document.getElementById("platform-view")?.classList.toggle("hidden", !isPlat);
    document.getElementById("platformModeTabs")?.classList.toggle("hidden", !isPlat);
    document.getElementById("introFormTabs")?.classList.toggle("hidden", isPlat);
    document.getElementById("btnBackToIntro")?.classList.toggle("hidden", !isPlat);
    window.scrollTo({ top: 0, behavior: "instant" });
    if (isPlat) {
      setTimeout(() => {
        resizeLearnCanvas();
        if (lastLearnResult) {
          drawLearnCanvas(lastLearnResult);
          drawAlgorithmDiagram(lastLearnResult);
        }
      }, 60);
    }
  };

  if (curtain) {
    curtain.classList.remove("hidden");
    setTimeout(applyView, 360);
    setTimeout(() => curtain.classList.add("hidden"), 790);
  } else {
    applyView();
  }
}

// --- Corner 4-Style Dots (Legacy no-op) ---
function setupCornerStyleDots() {}

function setupStageTilt() {}

// --- Backend Health & Toasts ---
async function checkBackendConnection() {
  const dot = document.getElementById("backendStatusDot");
  const text = document.getElementById("backendStatusText");
  if (!dot || !text) return;
  try {
    const res = await fetch(API_BASE.replace("/api/v1", "/health/"));
    if (res.ok) {
      dot.className = "w-2 h-2 rounded-full bg-emerald-500 animate-pulse";
      text.textContent = "API ONLINE";
    } else throw new Error();
  } catch {
    dot.className = "w-2 h-2 rounded-full bg-accent";
    text.textContent = "API OFFLINE";
  }
}

function showToast(msg, type = "info") {
  const box = document.getElementById("toastContainer");
  const div = document.createElement("div");
  div.className = `pointer-events-auto aura-card px-4 py-2.5 font-body text-body-md shadow-lg ${
    type === "error" ? "border-l-4 border-accent" : "border-l-4 border-light-primary"
  }`;
  div.textContent = msg;
  box.appendChild(div);
  setTimeout(() => div.remove(), 3200);
}

// --- Upload & Datasets ---
function setupUpload() {
  const dz = document.getElementById("dropZone");
  const input = document.getElementById("fileInput");
  dz.addEventListener("click", () => input.click());
  input.addEventListener("change", (e) => { if (e.target.files.length) uploadFile(e.target.files[0]); });
  dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("border-light-primary"); });
  dz.addEventListener("dragleave", () => dz.classList.remove("border-light-primary"));
  dz.addEventListener("drop", (e) => {
    e.preventDefault();
    dz.classList.remove("border-light-primary");
    if (e.dataTransfer.files.length) uploadFile(e.dataTransfer.files[0]);
  });
}

async function loadSample(sampleName) {
  const wrap = document.getElementById("uploadProgressWrap");
  wrap.classList.remove("hidden");
  try {
    const res = await fetch(`${API_BASE}/datasets/sample/${sampleName}`, { method: "POST" });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Sample load failed");
    showToast(`Loaded ${data.filename}`);
    await loadDatasets();
    await selectDataset(data.id);
  } catch (err) {
    showToast(err.message, "error");
  } finally {
    wrap.classList.add("hidden");
  }
}

async function uploadFile(file) {
  const wrap = document.getElementById("uploadProgressWrap");
  wrap.classList.remove("hidden");
  const fd = new FormData();
  fd.append("file", file);
  try {
    const res = await fetch(`${API_BASE}/datasets/upload`, { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Upload failed");
    showToast(`Uploaded ${data.filename}`);
    await loadDatasets();
    await selectDataset(data.id);
  } catch (err) {
    showToast(err.message, "error");
  } finally {
    wrap.classList.add("hidden");
  }
}

async function loadDatasets() {
  const wrap = document.getElementById("datasetList");
  try {
    const res = await fetch(`${API_BASE}/datasets/`);
    if (!res.ok) {
      if (wrap) wrap.innerHTML = `<p class="text-accent font-label text-label-sm">API returned HTTP ${res.status}. Click REFRESH or a sample above.</p>`;
      return;
    }
    const list = await res.json();
    if (!list.length) {
      wrap.innerHTML = `<p class="aura-muted">Loading starter dataset (telco_churn)...</p>`;
      await loadSample("telco_churn");
      return;
    }
    wrap.innerHTML = list.map((d) => {
      const isSel = d.id === currentDatasetId;
      return `
      <div onclick="selectDataset('${d.id}')" class="px-3.5 py-2.5 rounded-2xl cursor-pointer flex items-center justify-between gap-3 transition-all ${
        isSel
          ? "bg-white border-2 border-[var(--deep)] shadow-sm"
          : "bg-white/75 border border-[var(--line)] hover:border-[var(--primary2)] hover:bg-white"
      }">
        <span class="font-body text-sm font-semibold truncate text-[var(--ink)]">${d.filename}</span>
        <span class="font-label text-xs shrink-0 flex items-center gap-2">
          <span class="aura-muted">${d.row_count ?? "?"}×${d.column_count ?? "?"}</span>
          <span class="rounded-full bg-[var(--card)] px-2 py-0.5 text-[var(--deep)] font-bold">${d.quality_score != null ? Math.round(d.quality_score) : "—"}/100</span>
        </span>
      </div>
    `;
    }).join("");

    if (!currentDatasetId && list.length > 0) selectDataset(list[0].id);
  } catch (err) {
    console.error(err);
    if (wrap) wrap.innerHTML = `<p class="aura-muted">Backend waking up... click REFRESH in a few seconds.</p>`;
  }
}

async function selectDataset(datasetId) {
  currentDatasetId = datasetId;
  loadDatasets();
  try {
    const [dsRes, prevRes, qualRes, taskRes, algoRes, profRes] = await Promise.all([
      fetch(`${API_BASE}/datasets/${datasetId}`),
      fetch(`${API_BASE}/datasets/${datasetId}/preview?rows=40`),
      fetch(`${API_BASE}/datasets/${datasetId}/quality`),
      fetch(`${API_BASE}/datasets/${datasetId}/tasks`),
      fetch(`${API_BASE}/datasets/${datasetId}/algorithms`),
      fetch(`${API_BASE}/datasets/${datasetId}/profile`),
    ]);
    const ds = await dsRes.json();
    const prev = await prevRes.json();
    const qual = await qualRes.json();
    const tasks = await taskRes.json();
    const algoData = await algoRes.json();
    const prof = await profRes.json();
    lastDatasetMeta = ds;
    lastQualityData = qual;
    lastProfileData = prof;

    document.getElementById("activeDatasetPill").textContent = ds.filename.toUpperCase();
    document.getElementById("datasetShapeBadge").textContent = `${ds.row_count ?? 0} ROWS × ${ds.column_count ?? 0} COLS`;

    const score = qual.quality_score != null ? Math.round(qual.quality_score) : 0;
    document.getElementById("qualityScoreBig").textContent = score;
    document.getElementById("qualityRing").style.strokeDashoffset = 314 - (score / 100) * 314;
    document.getElementById("qualityGradeLabel").textContent = score >= 85 ? "Excellent Health" : score >= 50 ? "Fair" : "Needs Cleaning";

    const cols = tasks.columns || [];
    const select = document.getElementById("targetSelect");
    select.innerHTML = `<option value="">(None — Clustering)</option>` + cols.map((c) =>
      `<option value="${c}" ${c === ds.target_column ? "selected" : ""}>${c}</option>`
    ).join("");
    refreshCustomSelect(select);

    // Input feature checkboxes
    const usable = cols.filter((c) => c !== ds.target_column);
    selectedFeatures = [...usable];
    renderFeatureCheckboxes(usable);

    setProblemType(algoData.inferred_mode || "classification", false);
    all20Algorithms = algoData.algorithms || [];
    renderCategoryCards(algoData.inferred_mode || "classification", tasks);
    render20Algorithms();

    const firstPossible = all20Algorithms.find((a) => a.possible) || all20Algorithms[0];
    if (firstPossible) selectAlgoForLearning(firstPossible);
  } catch (err) {
    showToast("Failed to load dataset", "error");
  }
}

function renderFeatureCheckboxes(cols) {
  document.getElementById("featureCheckboxes").innerHTML = cols.map((col) => {
    const active = selectedFeatures.includes(col);
    return `
      <button type="button" onclick="toggleFeature('${col}')" class="aura-pill px-3 py-1 font-label text-xs transition ${
        active
          ? "bg-white border border-[var(--primary2)]/50 text-[var(--deep)] font-semibold shadow-sm"
          : "bg-white/45 border border-[var(--line)] text-[var(--muted)] line-through opacity-65"
      }">${active ? "✓ " : ""}${col}</button>
    `;
  }).join("");
}

function toggleFeature(col) {
  if (selectedFeatures.includes(col)) {
    if (selectedFeatures.length <= 1) return showToast("Keep at least 1 input feature.");
    selectedFeatures = selectedFeatures.filter((c) => c !== col);
  } else {
    selectedFeatures.push(col);
  }
  const target = document.getElementById("targetSelect").value;
  const allCols = Array.from(document.getElementById("targetSelect").options).map((o) => o.value).filter((v) => v && v !== target);
  renderFeatureCheckboxes(allCols);
  runRealLearningExperiment();
}

function setupProblemTypeButtons() {
  document.querySelectorAll(".ptype-btn").forEach((btn) => {
    btn.addEventListener("click", () => setProblemType(btn.dataset.ptype, true));
  });
}

function setProblemType(ptype, rerun) {
  activeProblemType = ptype;
  document.querySelectorAll(".ptype-btn").forEach((b) => {
    const on = b.dataset.ptype === ptype;
    b.classList.toggle("aura-primary-btn", on);
    b.classList.toggle("text-[var(--muted)]", !on);
  });
  if (rerun && all20Algorithms.length) {
    const match = all20Algorithms.find((a) => a.category === ptype);
    if (match) selectAlgoForLearning(match);
  }
}

async function saveTargetColumn() {
  if (!currentDatasetId) return showToast("Select a dataset first.");
  const target = document.getElementById("targetSelect").value || null;
  const res = await fetch(`${API_BASE}/datasets/${currentDatasetId}/target`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ target_column: target }),
  });
  if (res.ok) {
    showToast(`Target updated to ${target || "Unsupervised"}`);
    await selectDataset(currentDatasetId);
  }
}

// --- Stage 1: 3 Ranked Problem-Type Overview Cards ---
function renderCategoryCards(inferredMode, tasksData) {
  const grid = document.getElementById("category-3-grid");
  if (!grid) return;

  const target = lastDatasetMeta?.target_column;
  const rows = lastDatasetMeta?.row_count ?? 0;
  const cols = lastDatasetMeta?.column_count ?? 0;
  const bestMode = (inferredMode || "classification").toLowerCase();

  const meta = {
    classification: {
      title: "Classification",
      icon: "category",
      count: all20Algorithms.filter((a) => a.category === "classification").length || 9,
      whyGood: target
        ? `Your target column "${target}" contains discrete categories/classes. Classification models learn decision boundaries to predict which class a row belongs to.`
        : "Predicts discrete labels or categories (e.g., Yes/No, Churn/Stay, Risk Grade).",
      whyNot: target
        ? `Your target "${target}" is continuous numbers — predicting exact numeric values fits Regression better than Classification.`
        : "Requires a categorical target column; select one above or use Clustering instead.",
    },
    regression: {
      title: "Regression",
      icon: "trending_up",
      count: all20Algorithms.filter((a) => a.category === "regression").length || 8,
      whyGood: target
        ? `Your target column "${target}" is a continuous numeric value. Regression models learn trends and weights to predict exact quantities.`
        : "Predicts continuous numeric values (e.g., Price, Salary, Revenue).",
      whyNot: target
        ? `Your target "${target}" is categorical classes — Regression outputs continuous numbers, so Classification is a stronger fit.`
        : "Requires a numeric target column; select a numeric target above.",
    },
    clustering: {
      title: "Clustering",
      icon: "bubble_chart",
      count: all20Algorithms.filter((a) => a.category === "clustering").length || 3,
      whyGood: `Unsupervised discovery across your ${rows} rows and ${cols} columns — groups similar data points into natural clusters without needing a target label.`,
      whyNot: `Since you selected target "${target}", supervised ${bestMode === "regression" ? "Regression" : "Classification"} directly predicts "${target}", whereas Clustering only discovers hidden groups.`,
    },
  };

  // Order: #1 Best Match first, #2 Secondary/Clustering, #3 Least Ideal
  const order = bestMode === "regression"
    ? ["regression", "clustering", "classification"]
    : bestMode === "clustering"
      ? ["clustering", "classification", "regression"]
      : ["classification", "clustering", "regression"];

  grid.innerHTML = order.map((catKey, idx) => {
    const info = meta[catKey];
    const isBest = idx === 0;
    const catAlgos = all20Algorithms
      .filter((a) => a.category === catKey)
      .sort((a, b) => (a.rank || 99) - (b.rank || 99));
    const top3 = catAlgos.slice(0, 3);
    const anyPossible = catAlgos.some((a) => a.possible);
    const rankLabel = isBest ? "#1 BEST MATCH" : anyPossible ? `#${idx + 1} ALTERNATIVE` : `#${idx + 1} NOT IDEAL`;
    const rankCls = isBest
      ? "bg-emerald-500/15 text-emerald-700"
      : anyPossible
        ? "bg-[var(--card)] text-[var(--deep)]"
        : "bg-rose-500/10 text-rose-700";

    const reasonText = isBest ? info.whyGood : (catKey === "clustering" ? info.whyGood : info.whyNot);

    return `
      <article onclick="openCategoryAlgorithms('${catKey}')"
        class="aura-card aura-card-3d p-6 flex flex-col justify-between gap-5 cursor-pointer ${
          isBest ? "ring-2 ring-[var(--deep)] bg-gradient-to-br from-white to-[var(--card)]/45" : ""
        }">
        <div class="flex flex-col gap-4">
          <div class="flex items-center justify-between gap-2">
            <span class="aura-pill px-3 py-1 font-label text-[11px] font-bold ${rankCls}">${rankLabel}</span>
            <span class="font-label text-xs font-semibold aura-muted">${info.count} algorithms</span>
          </div>

          <div class="flex items-center gap-3">
            <div class="w-11 h-11 rounded-2xl ${isBest ? "aura-primary-btn" : "bg-[var(--card)] text-[var(--deep)]"} flex items-center justify-center shrink-0">
              <span class="material-symbols-outlined">${info.icon}</span>
            </div>
            <div>
              <h3 class="font-head text-2xl font-extrabold leading-tight">${info.title}</h3>
              <span class="text-xs text-[var(--muted)]">${isBest ? "Recommended for this dataset" : anyPossible ? "Available to explore" : "Better suited for other targets"}</span>
            </div>
          </div>

          <div class="rounded-2xl bg-[var(--bg)] border border-[var(--line)] p-4 text-sm leading-relaxed">
            <span class="font-head text-[11px] font-bold uppercase block mb-1 ${isBest ? "text-[var(--deep)]" : "text-[var(--muted)]"}">
              ${isBest ? "Why this fits best:" : "How this applies:"}
            </span>
            <span class="text-[var(--muted)]">${reasonText}</span>
          </div>

          <div>
            <span class="font-head text-[11px] font-bold uppercase text-[var(--muted)] block mb-2">Top Algorithms Inside</span>
            <div class="flex flex-wrap gap-1.5">
              ${top3.map((a) => `<span class="rounded-full bg-[var(--card)] px-3 py-1 text-xs font-bold text-[var(--deep)]">${a.name}</span>`).join("")}
            </div>
          </div>
        </div>

        <div class="flex items-center justify-between pt-3 border-t border-[var(--line)] text-sm font-bold text-[var(--deep)]">
          <span>Explore ${info.title} Algorithms</span>
          <span class="material-symbols-outlined text-[20px]">arrow_forward</span>
        </div>
      </article>
    `;
  }).join("");
}

function openCategoryAlgorithms(catKey) {
  activeAlgoFilter = catKey || "all";
  document.querySelectorAll(".algo-filter-btn").forEach((b) => {
    const on = b.dataset.algoFilter === activeAlgoFilter;
    b.classList.toggle("aura-primary-btn", on);
    b.classList.toggle("bg-white", !on);
    b.classList.toggle("border", !on);
    b.classList.toggle("border-[var(--line)]", !on);
    b.classList.toggle("aura-muted", !on);
  });

  const titleEl = document.getElementById("gallery-view-title");
  if (titleEl) {
    const labels = {
      all: "All 20 Algorithms · Ranked for Your Dataset",
      classification: "Classification Algorithms (9)",
      regression: "Regression Algorithms (8)",
      clustering: "Clustering Algorithms (3)",
    };
    titleEl.textContent = labels[activeAlgoFilter] || labels.all;
  }

  document.getElementById("learning-categories-view")?.classList.add("hidden");
  document.getElementById("learning-detail-view")?.classList.add("hidden");
  document.getElementById("learning-gallery-view")?.classList.remove("hidden");
  render20Algorithms();
  document.getElementById("learning-gallery-view")?.scrollIntoView({ behavior: "smooth", block: "start" });
}

function backToProblemTypes() {
  document.getElementById("learning-gallery-view")?.classList.add("hidden");
  document.getElementById("learning-detail-view")?.classList.add("hidden");
  document.getElementById("learning-categories-view")?.classList.remove("hidden");
  document.getElementById("learning-categories-view")?.scrollIntoView({ behavior: "smooth", block: "start" });
}

// --- All 20 Algorithms Explorer ---
function setupAlgoFilters() {
  document.querySelectorAll(".algo-filter-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeAlgoFilter = btn.dataset.algoFilter;
      document.querySelectorAll(".algo-filter-btn").forEach((b) => {
        const on = b === btn;
        b.classList.toggle("aura-primary-btn", on);
        b.classList.toggle("bg-white", !on);
        b.classList.toggle("border", !on);
        b.classList.toggle("border-[var(--line)]", !on);
        b.classList.toggle("aura-muted", !on);
      });
      render20Algorithms();
    });
  });
}

function setAlgoSort(sortBy) {
  activeAlgoSort = sortBy;
  render20Algorithms();
}

function getRankBadgeHTML(rank) {
  if (rank === 1) return `<span class="aura-pill px-3 py-1 font-label text-[11px] bg-amber-400/25 text-amber-800 font-bold">#1 🥇 GOLD</span>`;
  if (rank === 2) return `<span class="aura-pill px-3 py-1 font-label text-[11px] bg-slate-200 text-slate-800 font-bold">#2 🥈 SILVER</span>`;
  if (rank === 3) return `<span class="aura-pill px-3 py-1 font-label text-[11px] bg-orange-400/25 text-orange-800 font-bold">#3 🥉 BRONZE</span>`;
  return `<span class="aura-pill bg-[var(--card)] px-3 py-1 font-label text-[11px] font-bold text-[var(--deep)]">#${rank}</span>`;
}

const ALGO_BEGINNER_TIPS = {
  "Logistic Regression": "Draws a smooth S-curve to turn input numbers into a 0–100% probability. Best when you want a simple, explainable Yes/No baseline.",
  "Decision Tree": "Asks a flowchart of Yes/No questions on your features (like 'Age > 30?'). Easy to read by hand, though deep trees can overfit.",
  "Random Forest": "Builds many different Decision Trees and takes their majority vote. Much more accurate and stable than a single tree.",
  "Extra Trees": "Like Random Forest, but picks split thresholds randomly for extra speed and less overfitting on noisy data.",
  "Gradient Boosting": "Trains trees one after another, where each new tree fixes the mistakes of the previous ones. Strong on structured tables.",
  "XGBoost": "An optimized, regularized version of Gradient Boosting that handles missing values well and wins most tabular benchmarks.",
  "LightGBM": "Grows trees leaf-by-leaf for fast training on larger datasets while keeping high accuracy.",
  "KNN": "Looks at the K closest rows in your dataset and copies their majority answer. Simple and intuitive, but slower on huge datasets.",
  "SVM": "Finds the widest possible dividing street (margin) between classes, even using curved boundaries (RBF) when data isn't a straight line.",
  "Linear Regression": "Fits the best straight line through your data points to predict a number. Fast, transparent, and great as a starting baseline.",
  "Ridge Regression": "Linear Regression with an L2 penalty that shrinks large weights so correlated features don't destabilize predictions.",
  "Lasso Regression": "Linear Regression with an L1 penalty that can shrink weak feature weights all the way to zero (automatic feature selection).",
  "Decision Tree Regressor": "Splits data into regions using Yes/No rules and predicts the average target value in each leaf.",
  "Random Forest Regressor": "Averages predictions from dozens of Decision Trees so outliers don't skew your numeric forecast.",
  "Gradient Boosting Regressor": "Builds sequential trees that gradually reduce prediction errors on numeric targets.",
  "XGBoost Regressor": "High-accuracy boosting for numeric predictions with built-in regularization to prevent memorizing noise.",
  "LightGBM Regressor": "Fast histogram-based boosting for numeric targets — scales smoothly to larger spreadsheets.",
  "KMeans": "Groups rows into K clusters around center points (centroids) based on similarity — no target column needed.",
  "DBSCAN": "Finds densely packed groups of points of any shape and automatically flags isolated outliers as Noise (-1).",
  "Agglomerative Clustering": "Builds a hierarchy by merging the two closest points or clusters step by step until K groups remain.",
};

function render20Algorithms() {
  const grid = document.getElementById("algo-20-grid");
  if (!grid) return;
  const query = (document.getElementById("algo-search-input")?.value || "").trim().toLowerCase();
  let filtered = activeAlgoFilter === "all"
    ? [...all20Algorithms]
    : all20Algorithms.filter((a) => a.category === activeAlgoFilter);
  if (query) {
    filtered = filtered.filter((a) => a.name.toLowerCase().includes(query) || (a.summary || "").toLowerCase().includes(query));
  }

  if (activeAlgoSort === "category") {
    filtered.sort((a, b) => a.category.localeCompare(b.category) || a.rank - b.rank);
  } else {
    filtered.sort((a, b) => (a.rank || 99) - (b.rank || 99));
  }

  grid.innerHTML = filtered.map((algo, idx) => {
    const isActive = selectedAlgoObj.name === algo.name;
    return `
      <article onclick="selectAlgoByIndex(${all20Algorithms.indexOf(algo)})"
        class="aura-card aura-card-3d p-5 flex flex-col justify-between gap-4 cursor-pointer ${
          isActive ? "ring-2 ring-[var(--deep)] bg-[var(--card)]/40" : ""
        }">
        <div class="flex flex-col gap-3.5">
          <div class="flex items-center justify-between gap-2">
            ${getRankBadgeHTML(algo.rank || 0)}
            <span class="aura-pill px-3 py-1 font-label text-[11px] font-bold ${
              algo.possible ? "bg-emerald-500/15 text-emerald-700" : "bg-rose-500/10 text-rose-700"
            }">${algo.possible ? "● POSSIBLE" : "○ NOT IDEAL"}</span>
          </div>

          <div>
            <span class="font-label text-[11px] uppercase tracking-wider text-[var(--primary2)]">${algo.category}</span>
            <h3 class="font-head text-xl font-extrabold leading-snug mt-0.5">${algo.name}</h3>
            <p class="text-sm text-[var(--muted)] leading-relaxed mt-1.5">${algo.summary}</p>
          </div>

          <div class="rounded-2xl bg-[var(--bg)] border border-[var(--line)] p-4 text-xs leading-relaxed flex flex-col gap-2">
            <div>
              <span class="font-head text-[10px] font-bold uppercase block mb-0.5 ${algo.possible ? "text-[var(--deep)]" : "text-rose-700"}">
                ${algo.possible ? "Why it fits your data:" : "Why not ideal here:"}
              </span>
              <span class="text-[var(--ink)]">${algo.reason}</span>
            </div>
            <div class="pt-2 border-t border-[var(--line)]/70">
              <span class="font-head text-[10px] font-bold uppercase block mb-0.5 text-[var(--muted)]">In simple terms:</span>
              <span class="text-[var(--muted)]">${ALGO_BEGINNER_TIPS[algo.name] || algo.summary}</span>
            </div>
          </div>
        </div>

        <div class="flex items-center justify-between text-xs font-bold text-[var(--deep)] pt-3 border-t border-[var(--line)]">
          <span>Open 2D/3D Lab &amp; Math</span>
          <span class="material-symbols-outlined text-[18px]">arrow_forward</span>
        </div>
      </article>
    `;
  }).join("");
}

function selectAlgoByIndex(idx) {
  const algo = all20Algorithms[idx];
  if (!algo) return;
  document.getElementById("learning-gallery-view").classList.add("hidden");
  document.getElementById("learning-detail-view").classList.remove("hidden");
  selectAlgoForLearning(algo);
  render20Algorithms();
  setTimeout(() => {
    resizeLearnCanvas();
    if (lastLearnResult) {
      drawLearnCanvas(lastLearnResult);
      drawAlgorithmDiagram(lastLearnResult);
    }
  }, 50);
  document.getElementById("learning-detail-view").scrollIntoView({ behavior: "smooth", block: "start" });
}

function exitAlgorithmPage() {
  document.getElementById("learning-detail-view").classList.add("hidden");
  document.getElementById("learning-gallery-view").classList.remove("hidden");
  document.getElementById("learning-gallery-view").scrollIntoView({ behavior: "smooth", block: "start" });
}

function selectAlgoForLearning(algo) {
  selectedAlgoObj = algo;
  queryPoint = null;
  customPoints = null;
  stepIdx = -1;
  window.mathSampleIndex = 0;
  window.mathSampleCount = 1;
  document.getElementById("step-btn").textContent = "▶ Step (Final)";
  document.getElementById("compare-results-grid").classList.add("hidden");

  setProblemType(algo.category, false);
  document.getElementById("learn-algo-category-badge").textContent = `${algo.category.toUpperCase()} ALGORITHM`;
  document.getElementById("learn-algo-title").textContent = algo.name;
  document.getElementById("learn-algo-subtitle").textContent = algo.summary;

  // Populate "Why This Algorithm / Why Not" banner immediately at top
  const whyBadge = document.getElementById("learn-why-badge");
  const whyScore = document.getElementById("learn-why-score");
  const whyReason = document.getElementById("learn-why-reason");
  const whyBanner = document.getElementById("learn-why-banner");
  if (whyBadge && whyReason) {
    const ok = algo.possible !== false;
    whyBadge.textContent = ok ? "POSSIBLE ON THIS DATASET" : "NOT POSSIBLE / NOT IDEAL";
    whyBadge.className = `aura-pill px-2.5 py-0.5 font-label text-label-sm font-semibold ${
      ok ? "bg-emerald-500/15 text-emerald-700" : "bg-accent/15 text-accent"
    }`;
    if (whyBanner) {
      whyBanner.classList.toggle("border-l-accent", !ok);
      whyBanner.classList.toggle("border-l-light-primary", ok);
    }
    if (whyScore) whyScore.textContent = `RANK #${algo.rank ?? "—"} • ${algo.category.toUpperCase()}`;
    whyReason.textContent = algo.reason || algo.summary;
  }

  document.getElementById("learn-how-it-works").textContent = `${algo.summary} ${algo.reason}`;
  document.getElementById("learn-challenge-text").textContent =
    ALGO_CHALLENGES[algo.name] || "Click anywhere on the 2D chart to test a point, or adjust sliders below and watch Train vs Test scores!";
  const tLbl = document.getElementById("tutor-context-label");
  if (tLbl) tLbl.textContent = `CONNECTED TO: ${algo.name.toUpperCase()} (${algo.category.toUpperCase()})`;

  // Populate side-by-side comparison dropdown with same-category peers
  const peers = all20Algorithms.filter((a) => a.category === algo.category && a.name !== algo.name);
  const cmpSel = document.getElementById("compare-algo-select");
  if (cmpSel) {
    cmpSel.innerHTML = peers.map((p) => `<option value="${p.name}">${p.name}</option>`).join("");
    refreshCustomSelect(cmpSel);
  }

  resetLearnParams();
}

function resetLearnParams() {
  queryPoint = null;
  customPoints = null;
  stepIdx = -1;
  document.getElementById("step-btn").textContent = "▶ Step (Final)";
  const specs = getParamSpecForAlgo(selectedAlgoObj.name);
  learnParams = {};
  specs.forEach((s) => { learnParams[s.key] = s.def; });
  renderLearnParamControls(specs);
  runRealLearningExperiment();
}

function renderLearnParamControls(specs) {
  const grid = document.getElementById("learn-params-grid");
  grid.innerHTML = specs.map((s) => {
    if (s.type === "select") {
      return `
        <label class="aura-card-alt p-3.5 flex flex-col gap-1.5">
          <span class="font-body text-label-lg">${s.label}</span>
          <select onchange="updateLearnParam('${s.key}', this.value)" class="sense-select">
            ${s.options.map((o) => `<option value="${o}" ${learnParams[s.key] === o ? "selected" : ""}>${o.toUpperCase()}</option>`).join("")}
          </select>
        </label>
      `;
    }
    return `
      <label class="aura-card-alt p-3.5 flex flex-col gap-1.5">
        <div class="flex justify-between">
          <span class="font-body text-label-lg">${s.label}</span>
          <span id="param-val-${s.key}" class="font-label text-label-sm">${learnParams[s.key]}</span>
        </div>
        <input type="range" min="${s.min}" max="${s.max}" step="${s.step}" value="${learnParams[s.key]}"
          oninput="updateLearnParam('${s.key}', Number(this.value))"
          class="w-full h-2 rounded-full accent-light-primary cursor-pointer">
      </label>
    `;
  }).join("");
  initCustomSelects();
}

function updateLearnParam(key, val) {
  learnParams[key] = val;
  const lbl = document.getElementById(`param-val-${key}`);
  if (lbl) lbl.textContent = val;
  runRealLearningExperiment();
}

// --- Real Backend Learning Experiment ---
async function runRealLearningExperiment() {
  if (!currentDatasetId) return;
  const targetCol = document.getElementById("targetSelect")?.value || null;
  try {
    const res = await fetch(`${API_BASE}/datasets/${currentDatasetId}/learn`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        algorithm: selectedAlgoObj.name,
        problem_type: activeProblemType,
        target_column: targetCol,
        feature_columns: selectedFeatures,
        params: learnParams,
        query_point: queryPoint,
        custom_points: customPoints,
        sample_index: window.mathSampleIndex || 0,
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      document.getElementById("learn-live-insight").textContent = data.detail || "Cannot run this algorithm on the current target/features.";
      return;
    }
    lastLearnResult = data;
    document.getElementById("learn-pca-badge").classList.toggle("hidden", !data.pca_used);
    if (viewDim === "3d") {
      const lbls3d = data.axis_labels_3d || data.axis_labels || ["X", "Y", "Z"];
      document.getElementById("learn-axis-badge").textContent = `3D: ${lbls3d[0]} × ${lbls3d[1]} × ${lbls3d[2] || "Z"}`.toUpperCase();
    } else {
      document.getElementById("learn-axis-badge").textContent = `2D: ${data.axis_labels[0]} vs ${data.axis_labels[1]}`.toUpperCase();
      draw2DAlgorithmDiagram(data);
      draw2DDataSpace(data, document.getElementById("learn-canvas"));
    }
    renderLearnMetrics(data);
  } catch (err) {
    console.error(err);
  }
}

function resizeLearnCanvas() {
  ["learn-canvas", "learn-diagram-canvas"].forEach((id) => {
    const c = document.getElementById(id);
    if (!c || !c.parentElement) return;
    const r = c.parentElement.getBoundingClientRect();
    if (r.width > 0 && r.height > 0) {
      c.width = r.width;
      c.height = r.height;
      if (!lastLearnResult) {
        const ctx = c.getContext("2d");
        ctx.fillStyle = "#0B0F11";
        ctx.fillRect(0, 0, c.width, c.height);
      }
    }
  });
}

function loop3D() {
  cam3D.time += 0.025;
  if (cam3D.autoOrbit && !cam3D.dragging) {
    cam3D.yaw += 0.0045;
  }
  const detailVisible = !document.getElementById("learning-detail-view")?.classList.contains("hidden");
  if (detailVisible && lastLearnResult && viewDim === "3d") {
    draw3DAlgorithmDiagram(lastLearnResult);
    draw3DDataSpace(lastLearnResult);
  }
  requestAnimationFrame(loop3D);
}

// 3D Animated Algorithm Architecture Diagram
function draw3DAlgorithmDiagram(data) {
  const c = document.getElementById("learn-diagram-canvas");
  if (!c) return;
  if (c.width === 0) resizeLearnCanvas();
  const ctx = c.getContext("2d");
  const w = c.width, h = c.height;
  ctx.fillStyle = "#0B0F11";
  ctx.fillRect(0, 0, w, h);

  const name = (data.algorithm || selectedAlgoObj.name || "").toLowerCase();
  const cols = (data.experiment_context?.features || selectedFeatures || ["x1", "x2", "x3"]).slice(0, 4);
  const target = data.experiment_context?.target || "Cluster";
  const badge = document.getElementById("learn-diagram-badge");

  const nodes = [];
  const edges = [];

  if (name.includes("logistic") || name.includes("linear") || name.includes("ridge") || name.includes("lasso")) {
    const isLog = name.includes("logistic");
    badge.textContent = isLog ? "3D SIGMOID FLOW" : "3D LINEAR HYPERPLANE";
    cols.forEach((col, i) => {
      const ang = (i / Math.max(1, cols.length)) * Math.PI * 2;
      nodes.push({ id: i, x: -1.1, y: Math.sin(ang) * 0.75, z: Math.cos(ang) * 0.75, r: 9, color: "#436CF5", label: col });
      edges.push([i, cols.length]);
    });
    nodes.push({ id: cols.length, x: 0, y: 0, z: 0, r: 14, color: "#1D4ED8", label: isLog ? "σ(Σwx)" : "Σwx+b" });
    nodes.push({ id: cols.length + 1, x: 1.15, y: 0, z: 0, r: 13, color: "#FF5168", label: target });
    edges.push([cols.length, cols.length + 1]);
  } else if (name.includes("decision tree")) {
    badge.textContent = "3D DECISION TREE PYRAMID";
    const depth = Math.min(3, Math.max(2, Number(learnParams.max_depth || 3)));
    nodes.push({ id: 0, x: 0, y: 0.9, z: 0, r: 12, color: "#1D4ED8", label: `${cols[0] || "f1"} <= μ` });
    nodes.push({ id: 1, x: -0.75, y: 0.1, z: 0.45, r: 10, color: depth > 2 ? "#436CF5" : "#FF5168", label: depth > 2 ? `${cols[1] || "f2"} <= σ` : "Leaf A" });
    nodes.push({ id: 2, x: 0.75, y: 0.1, z: -0.45, r: 10, color: depth > 2 ? "#436CF5" : "#FF5168", label: depth > 2 ? `${cols[2] || "f3"} > 0` : "Leaf B" });
    edges.push([0, 1], [0, 2]);
    if (depth > 2) {
      [[-1.1, -0.7, 0.7], [-0.4, -0.7, 0.2], [0.4, -0.7, -0.2], [1.1, -0.7, -0.7]].forEach((p, idx) => {
        nodes.push({ id: 3 + idx, x: p[0], y: p[1], z: p[2], r: 8, color: "#FF5168", label: `Leaf ${idx + 1}` });
        edges.push([idx < 2 ? 1 : 2, 3 + idx]);
      });
    }
  } else if (name.includes("random forest") || name.includes("extra trees")) {
    badge.textContent = "3D ENSEMBLE TREE CAROUSEL";
    const nTrees = 5;
    nodes.push({ id: 0, x: 0, y: 0.75, z: 0, r: 14, color: "#FF5168", label: "Vote / Mean" });
    for (let i = 0; i < nTrees; i++) {
      const ang = (i / nTrees) * Math.PI * 2 + cam3D.time * 0.2;
      nodes.push({ id: i + 1, x: Math.cos(ang) * 1.05, y: -0.35, z: Math.sin(ang) * 1.05, r: 11, color: "#436CF5", label: `Tree #${i + 1}` });
      edges.push([i + 1, 0]);
    }
  } else if (name.includes("boosting") || name.includes("xgboost") || name.includes("lightgbm")) {
    badge.textContent = "3D SEQUENTIAL BOOSTING CHAIN";
    for (let i = 0; i < 4; i++) {
      const x = -1.1 + i * 0.73;
      const y = Math.sin(i * 1.2 + cam3D.time) * 0.25;
      nodes.push({ id: i, x, y, z: (i % 2 === 0 ? 0.35 : -0.35), r: 11, color: i === 3 ? "#FF5168" : "#436CF5", label: i === 3 ? "Σ η·f(x)" : `Tree ${i + 1}` });
      if (i > 0) edges.push([i - 1, i]);
    }
  } else if (name.includes("knn")) {
    badge.textContent = `3D K=${learnParams.n_neighbors || 5} NEIGHBOR SPHERE`;
    nodes.push({ id: 0, x: 0, y: 0, z: 0, r: 13, color: "#FFFFFF", label: "Query" });
    const k = Math.min(8, Number(learnParams.n_neighbors || 5));
    for (let i = 0; i < k; i++) {
      const phi = Math.acos(1 - (2 * (i + 0.5)) / k);
      const theta = Math.PI * (1 + Math.sqrt(5)) * i;
      nodes.push({ id: i + 1, x: Math.sin(phi) * Math.cos(theta) * 0.95, y: Math.cos(phi) * 0.95, z: Math.sin(phi) * Math.sin(theta) * 0.95, r: 8, color: i % 2 === 0 ? "#436CF5" : "#FF5168", label: `N${i + 1}` });
      edges.push([0, i + 1]);
    }
  } else {
    badge.textContent = `3D ${selectedAlgoObj.name.toUpperCase()}`;
    const k = Math.max(3, Math.min(6, Number(learnParams.n_clusters || 3) + 1));
    nodes.push({ id: 0, x: 0, y: 0.7, z: 0, r: 13, color: "#FF5168", label: target });
    for (let i = 0; i < k; i++) {
      const ang = (i / k) * Math.PI * 2;
      nodes.push({ id: i + 1, x: Math.cos(ang) * 0.95, y: -0.35, z: Math.sin(ang) * 0.95, r: 9, color: "#436CF5", label: cols[i % cols.length] || `Node ${i + 1}` });
      edges.push([i + 1, 0]);
    }
  }

  // Project and depth-sort
  const proj = nodes.map((n) => ({ ...n, ...project3D(n.x, n.y, n.z, w, h) }));
  edges.forEach(([a, b], idx) => {
    const p1 = proj[a], p2 = proj[b];
    if (!p1 || !p2) return;
    ctx.beginPath();
    ctx.moveTo(p1.sx, p1.sy);
    ctx.lineTo(p2.sx, p2.sy);
    ctx.strokeStyle = "rgba(145,167,255,0.45)";
    ctx.lineWidth = 1.8;
    ctx.stroke();
    // Animated traveling signal pulse along 3D edge
    const t = (cam3D.time * 0.7 + idx * 0.22) % 1;
    const px = p1.sx + (p2.sx - p1.sx) * t;
    const py = p1.sy + (p2.sy - p1.sy) * t;
    ctx.beginPath();
    ctx.arc(px, py, 3.2, 0, Math.PI * 2);
    ctx.fillStyle = "#FF5168";
    ctx.fill();
  });

  proj.sort((a, b) => b.depth - a.depth).forEach((p) => {
    draw3DOrb(ctx, p.sx, p.sy, p.r * p.scale, p.color);
    ctx.fillStyle = "#E0E3E6";
    ctx.font = '11px "Fira Code", monospace';
    ctx.textAlign = "center";
    ctx.fillText(String(p.label).slice(0, 13), p.sx, p.sy + p.r * p.scale + 13);
  });
  ctx.textAlign = "left";
}

// 3D Interactive Data Space, Decision Surfaces, Residuals & Centroids
function draw3DDataSpace(data) {
  const c = document.getElementById("learn-canvas");
  if (!c) return;
  if (c.width === 0) resizeLearnCanvas();
  const ctx = c.getContext("2d");
  const w = c.width, h = c.height;
  ctx.fillStyle = "#0B0F11";
  ctx.fillRect(0, 0, w, h);

  // Draw 3D wireframe bounding cube [-1.2..1.2]
  const corners = [
    [-1.2, -1.0, -1.2], [1.2, -1.0, -1.2], [1.2, -1.0, 1.2], [-1.2, -1.0, 1.2],
    [-1.2, 1.0, -1.2], [1.2, 1.0, -1.2], [1.2, 1.0, 1.2], [-1.2, 1.0, 1.2],
  ].map(([x, y, z]) => project3D(x, y, z, w, h));
  const cubeEdges = [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]];
  ctx.strokeStyle = "rgba(255,255,255,0.12)";
  ctx.lineWidth = 1;
  cubeEdges.forEach(([a, b]) => {
    ctx.beginPath(); ctx.moveTo(corners[a].sx, corners[a].sy); ctx.lineTo(corners[b].sx, corners[b].sy); ctx.stroke();
  });

  const palette = ["#436CF5", "#FF5168", "#10B981", "#F59E0B", "#A78BFA"];
  const pts = data.points || [];
  if (!pts.length) return;

  // Normalize 3D coordinates into [-1.0, 1.0] cube
  const xs = pts.map((p) => p.x), ys = pts.map((p) => p.y ?? 0);
  const zs = pts.map((p) => (data.mode === "regression" ? p.y_actual : (p.z ?? 0)));
  const minX = Math.min(...xs), maxX = Math.max(...xs) || minX + 1;
  const minY = Math.min(...ys), maxY = Math.max(...ys) || minY + 1;
  const minZ = Math.min(...zs), maxZ = Math.max(...zs) || minZ + 1;
  const norm = (v, lo, hi) => ((v - lo) / Math.max(1e-6, hi - lo)) * 2 - 1;

  // Draw 3D Decision / Regression Surface Wireframe Mesh
  if (data.mode === "classification" && data.prob_grid) {
    const pg = data.prob_grid;
    const rows = pg.length, cols = pg[0]?.length || 0;
    ctx.strokeStyle = "rgba(255,81,104,0.22)";
    ctx.lineWidth = 1;
    for (let r = 0; r < rows; r += 3) {
      ctx.beginPath();
      for (let col = 0; col < cols; col += 2) {
        const nx = (col / Math.max(1, cols - 1)) * 2 - 1;
        const nz = (r / Math.max(1, rows - 1)) * 2 - 1;
        const ny = pg[r][col] * 1.6 - 0.8;
        const p = project3D(nx, ny, nz, w, h);
        col === 0 ? ctx.moveTo(p.sx, p.sy) : ctx.lineTo(p.sx, p.sy);
      }
      ctx.stroke();
    }
  } else if (data.mode === "regression" && data.surface_z) {
    const sz = data.surface_z;
    const rows = sz.length, cols = sz[0]?.length || 0;
    ctx.strokeStyle = "rgba(67,108,245,0.45)";
    ctx.lineWidth = 1.3;
    for (let r = 0; r < rows; r++) {
      ctx.beginPath();
      for (let col = 0; col < cols; col++) {
        const nx = (col / Math.max(1, cols - 1)) * 2 - 1;
        const nz = (r / Math.max(1, rows - 1)) * 2 - 1;
        const ny = Math.max(-1.1, Math.min(1.1, norm(sz[r][col], minZ, maxZ)));
        const p = project3D(nx, ny, nz, w, h);
        col === 0 ? ctx.moveTo(p.sx, p.sy) : ctx.lineTo(p.sx, p.sy);
      }
      ctx.stroke();
    }
  }

  // Project and depth-sort all 3D data points
  const projectedPts = pts.map((p) => {
    const nx = norm(p.x, minX, maxX);
    const nz = norm(p.y ?? 0, minY, maxY);
    const ny = data.mode === "regression" ? norm(p.y_actual, minZ, maxZ) : norm(p.z ?? 0, minZ, maxZ);
    const predY = data.mode === "regression" ? norm(p.y_pred, minZ, maxZ) : ny;
    const pr = project3D(nx, ny, nz, w, h);
    const prPred = data.mode === "regression" ? project3D(nx, predY, nz, w, h) : null;
    const color = data.mode === "classification"
      ? palette[p.label % palette.length]
      : data.mode === "regression"
        ? "#FF5168"
        : (p.cluster === -1 ? "#9CA3AF" : palette[p.cluster % palette.length]);
    return { ...pr, prPred, color };
  });

  projectedPts.sort((a, b) => b.depth - a.depth).forEach((p) => {
    if (p.prPred) {
      ctx.beginPath();
      ctx.moveTo(p.sx, p.sy);
      ctx.lineTo(p.prPred.sx, p.prPred.sy);
      ctx.strokeStyle = "rgba(255,81,104,0.45)";
      ctx.lineWidth = 1.2;
      ctx.stroke();
    }
    draw3DOrb(ctx, p.sx, p.sy, 5 * p.scale, p.color);
  });

  // 3D Pulsing K-Means Centroids
  if (data.mode === "clustering" && data.centroids_3d?.length) {
    data.centroids_3d.forEach((ct) => {
      const p = project3D(norm(ct[0], minX, maxX), norm(ct[2], minZ, maxZ), norm(ct[1], minY, maxY), w, h);
      const pulseR = (10 + Math.sin(cam3D.time * 3) * 2.5) * p.scale;
      draw3DOrb(ctx, p.sx, p.sy, pulseR, "#FFFFFF", "#E11D48");
    });
  }
}

function drawLearnCanvas(data) {
  if (viewDim === "3d") draw3DDataSpace(data);
  else draw2DDataSpace(data, document.getElementById("learn-canvas"));
}
function drawAlgorithmDiagram(data) {
  if (viewDim === "3d") draw3DAlgorithmDiagram(data);
  else draw2DAlgorithmDiagram(data);
}

// 2D Crisp Algorithm Architecture Diagram
function draw2DAlgorithmDiagram(data) {
  const c = document.getElementById("learn-diagram-canvas");
  if (!c) return;
  if (c.width === 0) resizeLearnCanvas();
  const ctx = c.getContext("2d");
  const w = c.width, h = c.height;
  ctx.fillStyle = "#0B0F11";
  ctx.fillRect(0, 0, w, h);

  const name = (data.algorithm || selectedAlgoObj.name || "").toLowerCase();
  const cols = (data.experiment_context?.features || selectedFeatures || ["x1", "x2"]).slice(0, 4);
  const target = data.experiment_context?.target || "Cluster";
  const badge = document.getElementById("learn-diagram-badge");

  const drawBox = (x, y, bw, bh, label, fill = "#1D4ED8") => {
    ctx.fillStyle = fill;
    ctx.beginPath(); ctx.roundRect(x - bw / 2, y - bh / 2, bw, bh, 8); ctx.fill();
    ctx.fillStyle = "#FFFFFF"; ctx.font = '11px "Fira Code", monospace'; ctx.textAlign = "center";
    ctx.fillText(label.slice(0, 14), x, y + 4);
    ctx.textAlign = "left";
  };

  if (name.includes("logistic") || name.includes("linear") || name.includes("ridge") || name.includes("lasso")) {
    const isLog = name.includes("logistic");
    badge.textContent = isLog ? "2D SIGMOID FLOW" : "2D LINEAR SUMMATION";
    const inX = 76, sumX = w * 0.45, curveX = w * 0.72, outX = w - 48;
    cols.forEach((col, i) => {
      const y = (h / (cols.length + 1)) * (i + 1);
      ctx.beginPath(); ctx.moveTo(inX, y); ctx.lineTo(sumX, h * 0.5);
      ctx.strokeStyle = "rgba(67,108,245,0.65)"; ctx.lineWidth = 2; ctx.stroke();
      drawBox(inX, y, 96, 26, col, "#272A2D");
    });
    drawBox(sumX, h * 0.5, 76, 36, "Σ(w·x)+b", "#1D4ED8");
    if (isLog) {
      ctx.beginPath();
      for (let t = 0; t <= 40; t++) {
        const nx = t / 40;
        const sx = curveX - 40 + nx * 80;
        const sy = h * 0.5 + 32 - (1 / (1 + Math.exp(-(nx - 0.5) * 10))) * 64;
        t === 0 ? ctx.moveTo(sx, sy) : ctx.lineTo(sx, sy);
      }
      ctx.strokeStyle = "#FF5168"; ctx.lineWidth = 2.5; ctx.stroke();
    } else {
      ctx.beginPath(); ctx.moveTo(sumX + 38, h * 0.5); ctx.lineTo(outX - 36, h * 0.5);
      ctx.strokeStyle = "#436CF5"; ctx.lineWidth = 2.5; ctx.stroke();
    }
    drawBox(outX, h * 0.5, 72, 32, target, "#E11D48");
  } else if (name.includes("decision tree")) {
    badge.textContent = "2D DECISION TREE SPLITS";
    const depth = Math.min(3, Math.max(2, Number(learnParams.max_depth || 3)));
    const rx = w * 0.5, ry = 54, c1x = w * 0.28, c2x = w * 0.72, cy = 134;
    ctx.strokeStyle = "rgba(183,196,255,0.45)"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(rx, ry); ctx.lineTo(c1x, cy); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(rx, ry); ctx.lineTo(c2x, cy); ctx.stroke();
    drawBox(rx, ry, 128, 30, `${cols[0] || "f1"} <= μ`, "#1D4ED8");
    drawBox(c1x, cy, 114, 28, depth > 2 ? `${cols[1] || "f2"} <= σ` : "Leaf A", depth > 2 ? "#1D4ED8" : "#E11D48");
    drawBox(c2x, cy, 114, 28, depth > 2 ? `${cols[2] || "f3"} > 0` : "Leaf B", depth > 2 ? "#1D4ED8" : "#E11D48");
    if (depth > 2) {
      [w * 0.16, w * 0.40, w * 0.60, w * 0.84].forEach((lx, i) => {
        ctx.beginPath(); ctx.moveTo(i < 2 ? c1x : c2x, cy); ctx.lineTo(lx, 214); ctx.stroke();
        drawBox(lx, 214, 78, 26, `Pred ${i % 2}`, "#E11D48");
      });
    }
  } else if (name.includes("random forest") || name.includes("extra trees")) {
    badge.textContent = "2D BAGGED FOREST ENSEMBLE";
    drawBox(66, h * 0.5, 96, 32, cols.slice(0, 2).join(", "), "#272A2D");
    [0.24, 0.5, 0.76].forEach((yf, i) => {
      const ty = h * yf;
      ctx.strokeStyle = "rgba(67,108,245,0.55)"; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(114, h * 0.5); ctx.lineTo(w * 0.45 - 48, ty); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(w * 0.45 + 48, ty); ctx.lineTo(w * 0.73 - 48, h * 0.5); ctx.stroke();
      drawBox(w * 0.45, ty, 96, 28, `Tree ${i + 1}`, "#1D4ED8");
    });
    drawBox(w * 0.73, h * 0.5, 96, 34, "Vote / Mean", "#0EA5E9");
    ctx.beginPath(); ctx.moveTo(w * 0.73 + 48, h * 0.5); ctx.lineTo(w - 92, h * 0.5); ctx.stroke();
    drawBox(w - 52, h * 0.5, 80, 32, target, "#E11D48");
  } else if (name.includes("boost") || name.includes("xgb") || name.includes("lgbm") || name.includes("lightgbm")) {
    badge.textContent = "2D SEQUENTIAL BOOSTING";
    const steps = ["Base ŷ₀", "+ Tree₁", "+ Tree₂", "+ Tree₃", target];
    steps.forEach((lbl, i) => {
      const x = 58 + ((w - 116) / (steps.length - 1)) * i;
      if (i < steps.length - 1) {
        ctx.strokeStyle = "#38BDF8"; ctx.lineWidth = 2.2;
        ctx.beginPath(); ctx.moveTo(x + 36, h * 0.5); ctx.lineTo(x + ((w - 116) / (steps.length - 1)) - 36, h * 0.5); ctx.stroke();
      }
      drawBox(x, h * 0.5, 72, 32, lbl, i === 0 ? "#272A2D" : i === steps.length - 1 ? "#E11D48" : "#1D4ED8");
    });
  } else if (name.includes("knn")) {
    badge.textContent = "2D K-NEAREST NEIGHBORS";
    const qx = w * 0.5, qy = h * 0.5;
    const pts = [[-70, -50, "#436CF5"], [-55, 45, "#436CF5"], [65, -40, "#436CF5"], [75, 55, "#FF5168"], [-130, -10, "#FF5168"]];
    ctx.strokeStyle = "rgba(56,189,248,0.45)"; ctx.setLineDash([5, 4]); ctx.lineWidth = 1.6;
    ctx.beginPath(); ctx.arc(qx, qy, 92, 0, Math.PI * 2); ctx.stroke(); ctx.setLineDash([]);
    pts.forEach(([dx, dy, col], idx) => {
      if (idx < 3) {
        ctx.strokeStyle = "#FFFFFF"; ctx.setLineDash([4, 3]); ctx.beginPath(); ctx.moveTo(qx, qy); ctx.lineTo(qx + dx, qy + dy); ctx.stroke(); ctx.setLineDash([]);
      }
      ctx.fillStyle = col; ctx.beginPath(); ctx.arc(qx + dx, qy + dy, 7, 0, Math.PI * 2); ctx.fill();
    });
    drawBox(qx, qy, 82, 28, "Query (x)", "#1D4ED8");
  } else if (name.includes("svm")) {
    badge.textContent = "2D MAXIMUM-MARGIN SVM";
    ctx.strokeStyle = "#60A5FA"; ctx.lineWidth = 3;
    ctx.beginPath(); ctx.moveTo(60, h - 36); ctx.lineTo(w - 60, 36); ctx.stroke();
    ctx.strokeStyle = "rgba(255,255,255,0.45)"; ctx.setLineDash([5, 5]); ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(40, h - 76); ctx.lineTo(w - 90, 26); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(90, h - 26); ctx.lineTo(w - 40, 76); ctx.stroke();
    ctx.setLineDash([]);
    drawBox(w * 0.28, h * 0.32, 108, 28, "Class A (+1)", "#436CF5");
    drawBox(w * 0.72, h * 0.68, 108, 28, "Class B (-1)", "#E11D48");
  } else if (name.includes("kmeans") || name.includes("dbscan") || name.includes("agglomerative")) {
    badge.textContent = name.includes("dbscan") ? "2D DENSITY RADIUS (ε)" : name.includes("agglomerative") ? "2D HIERARCHICAL MERGE" : "2D CENTROID CLUSTERING";
    if (name.includes("agglomerative")) {
      const xs = [w * 0.2, w * 0.35, w * 0.65, w * 0.8];
      xs.forEach((x) => { ctx.fillStyle = "#38BDF8"; ctx.beginPath(); ctx.arc(x, h - 42, 6, 0, Math.PI * 2); ctx.fill(); });
      ctx.strokeStyle = "#93C5FD"; ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(xs[0], h - 42); ctx.lineTo(xs[0], h * 0.55); ctx.lineTo(xs[1], h * 0.55); ctx.lineTo(xs[1], h - 42);
      ctx.moveTo(xs[2], h - 42); ctx.lineTo(xs[2], h * 0.55); ctx.lineTo(xs[3], h * 0.55); ctx.lineTo(xs[3], h - 42);
      ctx.moveTo((xs[0] + xs[1]) / 2, h * 0.55); ctx.lineTo((xs[0] + xs[1]) / 2, h * 0.25);
      ctx.lineTo((xs[2] + xs[3]) / 2, h * 0.25); ctx.lineTo((xs[2] + xs[3]) / 2, h * 0.55);
      ctx.stroke();
    } else {
      const centers = [[w * 0.32, h * 0.48, "#436CF5"], [w * 0.68, h * 0.52, "#10B981"]];
      centers.forEach(([cx, cy, col], i) => {
        ctx.strokeStyle = "rgba(255,255,255,0.28)"; ctx.setLineDash([4, 4]);
        ctx.beginPath(); ctx.arc(cx, cy, 58, 0, Math.PI * 2); ctx.stroke(); ctx.setLineDash([]);
        drawBox(cx, cy, 78, 28, name.includes("dbscan") ? `Core ${i + 1}` : `μ${i + 1}`, col);
      });
    }
  } else {
    badge.textContent = `2D ${selectedAlgoObj.name.toUpperCase()}`;
    drawBox(80, h * 0.5, 110, 32, cols.slice(0, 2).join(", "), "#272A2D");
    drawBox(w * 0.5, h * 0.5, 130, 36, selectedAlgoObj.name, "#1D4ED8");
    drawBox(w - 76, h * 0.5, 96, 32, target, "#E11D48");
    ctx.strokeStyle = "rgba(145,167,255,0.6)"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(135, h * 0.5); ctx.lineTo(w * 0.5 - 65, h * 0.5); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(w * 0.5 + 65, h * 0.5); ctx.lineTo(w - 124, h * 0.5); ctx.stroke();
  }
}

// 2D Interactive Data Space (supports Query Test Point, Drag Outlier, Step-by-Step, & Comparison)
function draw2DDataSpace(data, c) {
  if (!c) return;
  if (c.width === 0) {
    const r = c.parentElement.getBoundingClientRect();
    c.width = r.width || 480; c.height = r.height || 300;
  }
  const ctx = c.getContext("2d");
  const w = c.width, h = c.height;
  ctx.fillStyle = "#0B0F11";
  ctx.fillRect(0, 0, w, h);

  const palette = ["#436CF5", "#FF5168", "#10B981", "#F59E0B", "#A78BFA"];

  if (data.mode === "classification") {
    const { x_min, x_max, y_min, y_max } = data.bounds;
    const mapX = (x) => ((x - x_min) / Math.max(1e-6, x_max - x_min)) * w;
    const mapY = (y) => h - ((y - y_min) / Math.max(1e-6, y_max - y_min)) * h;

    const grid = data.grid || [];
    const rows = grid.length, cols = grid[0]?.length || 0;
    const cw = w / Math.max(1, cols), ch = h / Math.max(1, rows);
    for (let r = 0; r < rows; r++) {
      for (let col = 0; col < cols; col++) {
        const cls = grid[r][col];
        ctx.fillStyle = cls === 0 ? "rgba(67,108,245,0.18)" : cls === 1 ? "rgba(255,81,104,0.18)" : "rgba(16,185,129,0.18)";
        ctx.fillRect(col * cw, h - (r + 1) * ch, cw + 1, ch + 1);
      }
    }

    data.points.forEach((pt) => {
      const px = mapX(pt.x2d ?? pt.x), py = mapY(pt.y2d ?? pt.y);
      ctx.beginPath(); ctx.arc(px, py, 4.5, 0, Math.PI * 2);
      ctx.fillStyle = palette[pt.label % palette.length]; ctx.fill();
    });

    // Query Test Point + KNN Neighbor Rays
    if (data.query_result) {
      const qr = data.query_result;
      const qx = mapX(qr.x2d), qy = mapY(qr.y2d);
      (qr.neighbors || []).forEach((nb) => {
        ctx.beginPath(); ctx.moveTo(qx, qy); ctx.lineTo(mapX(nb.x2d), mapY(nb.y2d));
        ctx.strokeStyle = "#FFFFFF"; ctx.setLineDash([4, 3]); ctx.lineWidth = 1.6; ctx.stroke(); ctx.setLineDash([]);
      });
      ctx.beginPath(); ctx.arc(qx, qy, 8, 0, Math.PI * 2);
      ctx.fillStyle = "#FFFFFF"; ctx.fill(); ctx.lineWidth = 3; ctx.strokeStyle = "#E11D48"; ctx.stroke();
      ctx.fillStyle = "#FFFFFF"; ctx.font = '11px "Fira Code", monospace';
      ctx.fillText(`Pred: ${qr.predicted_label}${qr.probability != null ? ` (${Math.round(qr.probability * 100)}%)` : ""}`, qx + 12, qy - 8);
    }
  } else if (data.mode === "regression") {
    const pts = data.points || [];
    if (!pts.length) return;
    const xs = pts.map((p) => p.x);
    const ys = pts.flatMap((p) => [p.y_actual, p.y_pred]);
    const minX = Math.min(...xs), maxX = Math.max(...xs) || minX + 1;
    const minY = Math.min(...ys), maxY = Math.max(...ys) || minY + 1;
    const padL = 42, padR = 16, padT = 18, padB = 28;
    const mapX = (x) => padL + ((x - minX) / Math.max(1e-6, maxX - minX)) * (w - padL - padR);
    const mapY = (y) => h - padB - ((y - minY) / Math.max(1e-6, maxY - minY)) * (h - padT - padB);

    // Subtle gridlines & axes
    ctx.strokeStyle = "rgba(255,255,255,0.08)";
    ctx.lineWidth = 1;
    for (let g = 0; g <= 4; g++) {
      const gy = padT + (g / 4) * (h - padT - padB);
      ctx.beginPath(); ctx.moveTo(padL, gy); ctx.lineTo(w - padR, gy); ctx.stroke();
    }

    // Residual lines (subtle, sparse)
    pts.slice(0, 45).forEach((p) => {
      ctx.beginPath(); ctx.moveTo(mapX(p.x), mapY(p.y_actual)); ctx.lineTo(mapX(p.x), mapY(p.y_pred));
      ctx.strokeStyle = "rgba(255,81,104,0.28)"; ctx.lineWidth = 1; ctx.stroke();
    });

    // Actual data dots (crisp, translucent so dense areas stay readable)
    pts.forEach((p) => {
      ctx.beginPath(); ctx.arc(mapX(p.x), mapY(p.y_actual), 2.8, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(255, 81, 104, 0.72)"; ctx.fill();
    });

    // Binned smooth trend line so multi-feature tree/boosting curves don't zigzag wildly
    const rawCurve = data.curve || [];
    if (rawCurve.length > 1) {
      const bins = 18;
      const binned = [];
      for (let b = 0; b < bins; b++) {
        const bx0 = minX + (b / bins) * (maxX - minX);
        const bx1 = minX + ((b + 1) / bins) * (maxX - minX);
        const inBin = rawCurve.filter((pt) => pt.x >= bx0 && (b === bins - 1 ? pt.x <= bx1 : pt.x < bx1));
        if (inBin.length) {
          const avgY = inBin.reduce((s, pt) => s + pt.y_pred, 0) / inBin.length;
          binned.push({ x: (bx0 + bx1) / 2, y_pred: avgY });
        }
      }
      const linePts = binned.length >= 2 ? binned : rawCurve;
      ctx.beginPath();
      linePts.forEach((pt, idx) => {
        const px = mapX(pt.x), py = mapY(pt.y_pred);
        idx === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py);
      });
      ctx.strokeStyle = "#60A5FA"; ctx.lineWidth = 3; ctx.stroke();
    }

    // Compact legend
    ctx.fillStyle = "rgba(11,15,17,0.75)";
    ctx.fillRect(padL + 6, 6, 178, 20);
    ctx.fillStyle = "#FF5168"; ctx.beginPath(); ctx.arc(padL + 16, 16, 3.5, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = "#E5E7EB"; ctx.font = '10px "Fira Code", monospace';
    ctx.fillText("Actual", padL + 24, 19);
    ctx.strokeStyle = "#60A5FA"; ctx.lineWidth = 2.5;
    ctx.beginPath(); ctx.moveTo(padL + 74, 16); ctx.lineTo(padL + 90, 16); ctx.stroke();
    ctx.fillStyle = "#E5E7EB";
    ctx.fillText("Model Fit", padL + 95, 19);

    if (data.query_result) {
      const qx = mapX(data.query_result.x), qy = mapY(data.query_result.predicted_value);
      ctx.beginPath(); ctx.arc(qx, qy, 8, 0, Math.PI * 2);
      ctx.fillStyle = "#FFFFFF"; ctx.fill(); ctx.lineWidth = 3; ctx.strokeStyle = "#436CF5"; ctx.stroke();
      ctx.fillStyle = "#FFFFFF"; ctx.font = '11px "Fira Code", monospace';
      ctx.fillText(`ŷ = ${data.query_result.predicted_value}`, qx + 12, qy - 8);
    }
  } else {
    const pts = data.points || [];
    if (!pts.length) return;
    const xs = pts.map((p) => p.x), ys = pts.map((p) => p.y);
    const minX = Math.min(...xs) - 0.4, maxX = Math.max(...xs) + 0.4;
    const minY = Math.min(...ys) - 0.4, maxY = Math.max(...ys) + 0.4;
    const mapX = (x) => ((x - minX) / Math.max(1e-6, maxX - minX)) * w;
    const mapY = (y) => h - ((y - minY) / Math.max(1e-6, maxY - minY)) * h;

    const hist = data.step_history || [];
    const activeStep = stepIdx >= 0 && hist[stepIdx] ? hist[stepIdx] : null;
    const activeCentroids = activeStep ? activeStep.centroids : (data.centroids || []);

    pts.forEach((p, idx) => {
      const cl = activeStep ? activeStep.labels[idx] : p.cluster;
      ctx.beginPath(); ctx.arc(mapX(p.x), mapY(p.y), 4.5, 0, Math.PI * 2);
      ctx.fillStyle = cl === -1 ? "#9CA3AF" : palette[cl % palette.length];
      ctx.fill();
    });

    activeCentroids.forEach((ct) => {
      ctx.beginPath(); ctx.arc(mapX(ct[0]), mapY(ct[1]), 10, 0, Math.PI * 2);
      ctx.fillStyle = "#FFFFFF"; ctx.fill(); ctx.lineWidth = 3; ctx.strokeStyle = "#E11D48"; ctx.stroke();
    });
  }
}

// Side-by-Side "Spot the Difference" Model Comparison
async function runSideBySideComparison() {
  if (!currentDatasetId || !lastLearnResult) return;
  const peerName = document.getElementById("compare-algo-select").value;
  const targetCol = document.getElementById("targetSelect")?.value || null;
  const grid = document.getElementById("compare-results-grid");
  grid.classList.remove("hidden");

  const resB = await fetch(`${API_BASE}/datasets/${currentDatasetId}/learn`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      algorithm: peerName,
      problem_type: activeProblemType,
      target_column: targetCol,
      feature_columns: selectedFeatures,
      params: learnParams,
    }),
  });
  const dataB = await resB.json();
  if (!resB.ok) return showToast(dataB.detail || "Comparison failed", "error");

  const fmtScore = (d) =>
    d.mode === "classification" ? `Test Acc: ${(d.test_metrics.accuracy * 100).toFixed(1)}%`
      : d.mode === "regression" ? `Test R²: ${d.test_metrics.r2}`
      : `Silhouette: ${d.test_metrics.silhouette ?? "N/A"}`;

  document.getElementById("cmp-a-name").textContent = lastLearnResult.algorithm;
  document.getElementById("cmp-a-score").textContent = fmtScore(lastLearnResult);
  document.getElementById("cmp-b-name").textContent = dataB.algorithm;
  document.getElementById("cmp-b-score").textContent = fmtScore(dataB);

  const cmpA = document.getElementById("cmp-a-canvas");
  const cmpB = document.getElementById("cmp-b-canvas");
  [cmpA, cmpB].forEach((cv) => {
    if (cv && cv.clientWidth > 0) {
      cv.width = cv.clientWidth;
      cv.height = cv.clientHeight || 288;
    }
  });
  draw2DDataSpace(lastLearnResult, cmpA);
  draw2DDataSpace(dataB, cmpB);

  const verdictEl = document.getElementById("cmp-verdict");
  if (verdictEl) {
    if (lastLearnResult.mode === "classification") {
      const aAcc = lastLearnResult.test_metrics.accuracy, bAcc = dataB.test_metrics.accuracy;
      const win = aAcc >= bAcc ? lastLearnResult.algorithm : dataB.algorithm;
      verdictEl.innerHTML = `<strong>Winner: ${win}</strong> — ${lastLearnResult.algorithm} got <strong>${(aAcc * 100).toFixed(1)}%</strong> Test Accuracy vs <strong>${(bAcc * 100).toFixed(1)}%</strong> for ${dataB.algorithm}.`;
    } else if (lastLearnResult.mode === "regression") {
      const aR2 = lastLearnResult.test_metrics.r2, bR2 = dataB.test_metrics.r2;
      const win = aR2 >= bR2 ? lastLearnResult.algorithm : dataB.algorithm;
      verdictEl.innerHTML = `<strong>Winner: ${win}</strong> — ${lastLearnResult.algorithm} explained more variance (<strong>Test R² = ${aR2}</strong>, RMSE = ${lastLearnResult.test_metrics.rmse}) than ${dataB.algorithm} (<strong>Test R² = ${bR2}</strong>, RMSE = ${dataB.test_metrics.rmse}).`;
    } else {
      const aSil = lastLearnResult.test_metrics.silhouette ?? -1, bSil = dataB.test_metrics.silhouette ?? -1;
      const win = aSil >= bSil ? lastLearnResult.algorithm : dataB.algorithm;
      verdictEl.innerHTML = `<strong>Winner: ${win}</strong> — Silhouette score ${aSil} vs ${bSil} (closer to 1.0 = cleaner cluster separation).`;
    }
  }
}

function renderLearnMetrics(data) {
  const tm = data.train_metrics || {};
  const vm = data.test_metrics || {};
  const cards = document.getElementById("learn-metrics-cards");
  const diag = document.getElementById("learn-diagnostic-box");
  const insight = document.getElementById("learn-live-insight");

  // Render Formula Explanation, Live Applied Calculation & Clean Numbered Steps
  const mw = data.math_walkthrough;
  if (mw) {
    window.mathSampleIndex = mw.sample_index ?? 0;
    window.mathSampleCount = mw.sample_count ?? 1;
    const rLbl = document.getElementById("learn-math-row-label");
    if (rLbl) rLbl.textContent = `How the Model Calculates Row #${window.mathSampleIndex + 1} (of ${window.mathSampleCount})`;
    document.getElementById("learn-math-formula").textContent = mw.formula || "";
    const expEl = document.getElementById("learn-math-explanation");
    if (expEl) expEl.textContent = mw.formula_explanation || "";
    const appEl = document.getElementById("learn-math-applied");
    if (appEl) appEl.textContent = mw.applied_formula || "";
    const calcEl = document.getElementById("learn-math-calculated");
    if (calcEl) calcEl.textContent = mw.calculated_value || "";
    document.getElementById("learn-math-steps").innerHTML = (mw.steps || []).map((s, idx) => {
      const parts = String(s).split(" — ");
      const title = parts.length > 1 ? parts[0].replace(/^Step\s*\d+\s*/i, "").trim() : `Step ${idx + 1}`;
      const body = parts.length > 1 ? parts.slice(1).join(" — ") : s;
      return `
        <div class="py-3.5 flex items-start gap-3.5 tutor-msg-in">
          <span class="w-6 h-6 shrink-0 aura-pill bg-light-primary/15 text-light-primary font-label text-label-sm font-bold flex items-center justify-center mt-0.5">${idx + 1}</span>
          <div class="flex flex-col gap-0.5">
            <span class="font-body font-semibold text-body-md">${title || `Step ${idx + 1}`}</span>
            <p class="font-body text-body-md aura-muted leading-relaxed">${body}</p>
          </div>
        </div>
      `;
    }).join("");
  }

  if (data.mode === "classification") {
    cards.innerHTML = `
      <div class="aura-card-alt p-3"><span class="font-label text-label-sm aura-muted">TRAIN ACC</span><p class="font-display text-xl mt-1">${(tm.accuracy * 100).toFixed(1)}%</p></div>
      <div class="aura-card-alt p-3"><span class="font-label text-label-sm aura-muted">TEST ACC</span><p class="font-display text-xl mt-1">${(vm.accuracy * 100).toFixed(1)}%</p></div>
      <div class="aura-card-alt p-3"><span class="font-label text-label-sm aura-muted">F1 SCORE</span><p class="font-display text-xl mt-1">${vm.f1}</p></div>
      <div class="aura-card-alt p-3"><span class="font-label text-label-sm aura-muted">PRECISION</span><p class="font-display text-xl mt-1">${vm.precision}</p></div>
    `;
    diag.textContent = `Confusion Matrix: ${JSON.stringify(vm.confusion_matrix)}`;
    const gap = data.experiment_context?.overfitting_gap || 0;
    insight.textContent = gap > 0.12
      ? `Notice Train Acc (${(tm.accuracy * 100).toFixed(1)}%) is much higher than Test Acc (${(vm.accuracy * 100).toFixed(1)}%) — the model is overfitting!`
      : `Balanced generalization: Train (${(tm.accuracy * 100).toFixed(1)}%) vs Test (${(vm.accuracy * 100).toFixed(1)}%).`;
  } else if (data.mode === "regression") {
    cards.innerHTML = `
      <div class="aura-card-alt p-3"><span class="font-label text-label-sm aura-muted">TRAIN R²</span><p class="font-display text-xl mt-1">${tm.r2}</p></div>
      <div class="aura-card-alt p-3"><span class="font-label text-label-sm aura-muted">TEST R²</span><p class="font-display text-xl mt-1">${vm.r2}</p></div>
      <div class="aura-card-alt p-3"><span class="font-label text-label-sm aura-muted">MAE</span><p class="font-display text-xl mt-1">${vm.mae}</p></div>
      <div class="aura-card-alt p-3"><span class="font-label text-label-sm aura-muted">RMSE</span><p class="font-display text-xl mt-1">${vm.rmse}</p></div>
    `;
    diag.textContent = `Vertical pink lines show residual errors (Actual - Predicted). Lower RMSE/MAE is better.`;
    insight.textContent = `Test R² = ${vm.r2}. Try adjusting regularization or tree depth to reduce residual error.`;
  } else {
    cards.innerHTML = `
      <div class="aura-card-alt p-3"><span class="font-label text-label-sm aura-muted">CLUSTERS</span><p class="font-display text-xl mt-1">${vm.n_clusters}</p></div>
      <div class="aura-card-alt p-3"><span class="font-label text-label-sm aura-muted">NOISE PTS</span><p class="font-display text-xl mt-1">${vm.noise_points}</p></div>
      <div class="aura-card-alt p-3"><span class="font-label text-label-sm aura-muted">SILHOUETTE</span><p class="font-display text-xl mt-1">${vm.silhouette ?? "N/A"}</p></div>
      <div class="aura-card-alt p-3"><span class="font-label text-label-sm aura-muted">DAVIES-BOULDIN</span><p class="font-display text-xl mt-1">${vm.davies_bouldin ?? "N/A"}</p></div>
    `;
    diag.textContent = `Higher Silhouette (closer to 1.0) and lower Davies-Bouldin indicate well-separated clusters. Grey dots are DBSCAN noise (-1).`;
    insight.textContent = `Found ${vm.n_clusters} clusters with ${vm.noise_points} noise points.`;
  }
}

// --- Professional AutoML Mode: Training, Leaderboard, Chat, Predictions & Exports ---
async function startTraining() {
  if (!currentDatasetId) return showToast("Load or upload a dataset first.");
  const banner = document.getElementById("trainingStatusBanner");
  banner.classList.remove("hidden");
  document.getElementById("trainingStatusText").textContent = "Dispatching 5-fold cross-validation job...";

  try {
    const targetVal = document.getElementById("targetSelect")?.value || null;
    const res = await fetch(`${API_BASE}/training/datasets/${currentDatasetId}/train`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ task_type: null, target_column: targetVal }),
    });
    const job = await res.json();
    if (!res.ok) throw new Error(job.detail || "Failed to start training");

    document.getElementById("trainingJobIdLabel").textContent = `JOB ${job.id.slice(0, 8)}`;
    pollTrainingJob(job.id);
  } catch (err) {
    showToast(err.message, "error");
    banner.classList.add("hidden");
  }
}

function pollTrainingJob(jobId) {
  const timer = setInterval(async () => {
    try {
      const res = await fetch(`${API_BASE}/training/jobs/${jobId}`);
      const job = await res.json();
      document.getElementById("trainingStatusText").textContent = `Status: ${job.status.toUpperCase()} (${job.task_type})`;
      if (job.status === "completed") {
        clearInterval(timer);
        const lbRes = await fetch(`${API_BASE}/training/jobs/${jobId}/leaderboard`);
        const lb = await lbRes.json();
        currentJobId = jobId;
        renderLeaderboard(lb.models || [], lb.task_type);
        loadInitialAdvisorSummary(jobId);

        const best = (lb.models || []).find((m) => m.is_best) || (lb.models || [])[0];
        if (best?.id) {
          currentBestModelId = best.id;
          document.getElementById("activeModelBadge").textContent = `MODEL: ${best.model_name.toUpperCase()}`;
        }
        showToast(`Benchmark complete! Winner: ${lb.best_model}`);
      } else if (job.status === "failed") {
        clearInterval(timer);
        showToast(`Training failed: ${job.error_message}`, "error");
      }
    } catch { clearInterval(timer); }
  }, 1500);
}

function renderLeaderboard(models, taskType) {
  lastLeaderboardModels = models.map((m, idx) => ({ ...m, rank: idx + 1 }));
  lastLeaderboardTaskType = taskType;
  sortLeaderboard(document.getElementById("leaderboard-sort-select")?.value || "rank");
}

function sortLeaderboard(sortBy) {
  const wrap = document.getElementById("leaderboardWrap");
  if (!lastLeaderboardModels.length) { wrap.innerHTML = `<p>No models trained.</p>`; return; }
  const models = [...lastLeaderboardModels];
  if (sortBy === "speed") {
    models.sort((a, b) => (a.metrics?.training_time ?? 999) - (b.metrics?.training_time ?? 999));
  } else if (sortBy === "name") {
    models.sort((a, b) => a.model_name.localeCompare(b.model_name));
  } else {
    models.sort((a, b) => a.rank - b.rank);
  }
  const keys = Object.keys(models[0].metrics || {}).filter((k) => k !== "confusion_matrix").slice(0, 6);
  wrap.innerHTML = `
    <table class="w-full text-left border-collapse">
      <thead>
        <tr class="border-b border-light-outline-variant/40 font-label text-label-sm aura-muted">
          <th class="py-2.5 pr-4">RANK</th>
          <th class="py-2.5 pr-4">MODEL (${lastLeaderboardTaskType.toUpperCase()})</th>
          ${keys.map((k) => `<th class="py-2.5 pr-4">${k.toUpperCase()}</th>`).join("")}
        </tr>
      </thead>
      <tbody class="divide-y divide-light-outline-variant/30">
        ${models.map((m) => `
          <tr class="${m.is_best ? "bg-light-primary/10 font-semibold" : ""}">
            <td class="py-3 pr-4 whitespace-nowrap">${getRankBadgeHTML(m.rank)}</td>
            <td class="py-3 pr-4">${m.model_name}</td>
            ${keys.map((k) => `<td class="py-3 pr-4 font-label text-label-sm tabular-nums">${m.metrics[k] ?? "—"}</td>`).join("")}
          </tr>
        `).join("")}
      </tbody>
    </table>
  `;
}

document.getElementById("chatForm")?.addEventListener("submit", async (e) => {
  e.preventDefault();
  const input = document.getElementById("chatInput");
  const q = (input.value || "").trim();
  if (!q) return;
  input.value = "";
  await askAdvisor(q);
});

async function loadInitialAdvisorSummary(jobId) {
  document.getElementById("advisorSection").classList.remove("hidden");
  document.getElementById("chatMessages").innerHTML = "";
  const [winRes, loseRes] = await Promise.all([
    fetch(`${API_BASE}/training/jobs/${jobId}/chat`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question: "Why was the best model preferred?" }) }),
    fetch(`${API_BASE}/training/jobs/${jobId}/chat`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question: "Why did the other models perform worse?" }) }),
  ]);
  const winData = await winRes.json();
  const loseData = await loseRes.json();
  document.getElementById("modelRationaleContent").innerHTML = `
    <div class="p-3.5 aura-card-alt">${formatBold(winData.answer)}</div>
    <div class="p-3.5 aura-card-alt">${formatBold(loseData.answer)}</div>
  `;
  renderChatSuggestions(winData.suggested_questions || []);
  appendChatBubble("assistant", "Ask me why the winner beat others, check overfitting, or compare speed vs. accuracy!");
}

async function askAdvisor(question) {
  if (!currentJobId) return showToast("Train models first.");
  appendChatBubble("user", question);
  const res = await fetch(`${API_BASE}/training/jobs/${currentJobId}/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question }),
  });
  const data = await res.json();
  appendChatBubble("assistant", data.answer || "No response.");
  if (data.suggested_questions?.length) renderChatSuggestions(data.suggested_questions);
}

function appendChatBubble(role, text) {
  const box = document.getElementById("chatMessages");
  const div = document.createElement("div");
  div.className = role === "user"
    ? "ml-auto max-w-[85%] px-4 py-2.5 aura-pill aura-primary-btn font-body text-body-md"
    : "mr-auto max-w-[90%] px-4 py-2.5 aura-card-alt font-body text-body-md";
  div.innerHTML = formatBold(text);
  box.appendChild(div);
  box.scrollTop = box.scrollHeight;
}

function renderChatSuggestions(qs) {
  document.getElementById("chatSuggestions").innerHTML = qs.map((q) => `
    <button type="button" onclick="askAdvisor('${q.replace(/'/g, "\\'")}')" class="aura-pill aura-card-alt px-3 py-1 font-label text-label-sm hover:opacity-80">${q}</button>
  `).join("");
}

function formatBold(s) {
  return String(s).replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>");
}

async function runBatchPrediction() {
  if (!currentBestModelId) return showToast("Train a model first.");
  const input = document.getElementById("predictFileInput");
  if (!input.files.length) return showToast("Select a CSV/XLSX file.");
  const fd = new FormData();
  fd.append("file", input.files[0]);
  const res = await fetch(`${API_BASE}/predictions/models/${currentBestModelId}/predict`, { method: "POST", body: fd });
  const data = await res.json();
  if (!res.ok) return showToast(data.detail || "Prediction failed", "error");
  const box = document.getElementById("predictionResultBox");
  box.classList.remove("hidden");
  document.getElementById("predictionResultText").textContent = `Processed ${data.row_count} rows using ${data.model_name}.`;
  document.getElementById("predictionDownloadLink").href = `${API_BASE}/predictions/${data.id}/download`;
}

function downloadPipeline() {
  if (!currentBestModelId) return showToast("Train a model first.");
  window.open(`${API_BASE}/exports/models/${currentBestModelId}/pipeline`, "_blank");
}

async function exportPythonCode() {
  if (!currentBestModelId) return showToast("Train a model first.");
  const res = await fetch(`${API_BASE}/exports/models/${currentBestModelId}/code`);
  const code = await res.text();
  const pre = document.getElementById("exportedCodePreview");
  pre.classList.remove("hidden");
  pre.textContent = code;
}

// --- Random Data Switcher for Mathematical Proof ---
function pickRandomMathSample() {
  const maxN = Math.max(1, window.mathSampleCount || 1);
  window.mathSampleIndex = Math.floor(Math.random() * maxN);
  runRealLearningExperiment();
}

// --- Common Unified AI Tutor Chat (BYOK: Universal All-Provider Support) ---
function detectProviderFromKey(key) {
  if (key.startsWith("AIza")) return "gemini";
  if (key.startsWith("sk-ant-")) return "anthropic";
  if (key.startsWith("gsk_")) return "groq";
  if (key.startsWith("sk-or-")) return "openrouter";
  if (key.startsWith("sk-")) return "openai";
  return "custom";
}

function onTutorProviderChange() {
  const prov = document.getElementById("tutor-provider")?.value || "auto";
  document.getElementById("tutor-base-url")?.classList.toggle("hidden", prov !== "custom");
  saveTutorKey();
}

function saveTutorKey() {
  const key = (document.getElementById("tutor-api-key")?.value || "").trim();
  const provider = document.getElementById("tutor-provider")?.value || "auto";
  const baseUrl = (document.getElementById("tutor-base-url")?.value || "").trim();
  localStorage.setItem("senseml_tutor_key", key);
  localStorage.setItem("senseml_tutor_provider", provider);
  localStorage.setItem("senseml_tutor_base_url", baseUrl);
  const badge = document.getElementById("tutor-key-status");
  if (badge) {
    const resolved = provider === "auto" && key ? detectProviderFromKey(key) : provider;
    badge.textContent = key ? `${resolved.toUpperCase()} READY` : "FREE GROQ READY";
    badge.classList.toggle("text-emerald-700", Boolean(key));
  }
}

function loadTutorKey() {
  const key = localStorage.getItem("senseml_tutor_key") || "";
  const provider = localStorage.getItem("senseml_tutor_provider") || "auto";
  const baseUrl = localStorage.getItem("senseml_tutor_base_url") || "";
  const keyInput = document.getElementById("tutor-api-key");
  const provSel = document.getElementById("tutor-provider");
  const baseInput = document.getElementById("tutor-base-url");
  if (keyInput) keyInput.value = key;
  if (provSel) provSel.value = provider;
  if (baseInput) baseInput.value = baseUrl;
  onTutorProviderChange();
}

function askTutorQuick(q) {
  const input = document.getElementById("learnTutorInput");
  if (!input) return;
  input.value = q;
  document.getElementById("learnTutorForm")?.dispatchEvent(new Event("submit", { cancelable: true }));
}

document.getElementById("learnTutorForm")?.addEventListener("submit", async (e) => {
  e.preventDefault();
  const input = document.getElementById("learnTutorInput");
  const msg = (input.value || "").trim();
  if (!msg) return;
  input.value = "";

  const box = document.getElementById("learnTutorMessages");
  if (box.querySelector("p.text-center")) box.innerHTML = "";
  const uDiv = document.createElement("div");
  uDiv.className = "ml-auto max-w-[85%] px-3.5 py-2 aura-pill aura-primary-btn text-body-md tutor-msg-in";
  uDiv.textContent = msg;
  box.appendChild(uDiv);

  const aDiv = document.createElement("div");
  aDiv.className = "mr-auto max-w-[85%] px-3.5 py-2.5 aura-card text-body-md tutor-msg-in flex items-center gap-1.5";
  aDiv.innerHTML = `<span class="typing-dot"></span><span class="typing-dot"></span><span class="typing-dot"></span>`;
  box.appendChild(aDiv);
  box.scrollTop = box.scrollHeight;

  if (!currentDatasetId) {
    aDiv.textContent = "Please upload or select a dataset first.";
    return;
  }

  const res = await fetch(`${API_BASE}/datasets/${currentDatasetId}/tutor-chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      provider: document.getElementById("tutor-provider")?.value || "auto",
      api_key: document.getElementById("tutor-api-key")?.value || "",
      base_url: document.getElementById("tutor-base-url")?.value || "",
      question: msg,
      context: {
        algorithm: selectedAlgoObj.name,
        problem_type: activeProblemType,
        params: learnParams,
        train_metrics: lastLearnResult?.train_metrics,
        test_metrics: lastLearnResult?.test_metrics,
        math_walkthrough: lastLearnResult?.math_walkthrough,
      },
    }),
  });
  const data = await res.json();
  aDiv.className = "mr-auto max-w-[85%] px-3.5 py-2.5 aura-card text-body-md tutor-msg-in";
  aDiv.innerHTML = formatBold(data.answer || "No response.");
  if (data.using_free_groq && data.remaining_free != null) {
    const badge = document.getElementById("tutor-key-status");
    if (badge) badge.textContent = `FREE GROQ: ${data.remaining_free} LEFT`;
  }
  box.scrollTop = box.scrollHeight;
});

// --- Custom Styled Pill Dropdowns (Replaces native OS select menus) ---
function initCustomSelects() {
  document.querySelectorAll("select.sense-select").forEach((sel) => {
    refreshCustomSelect(sel);
  });
  if (!window._senseDdOutsideBound) {
    window._senseDdOutsideBound = true;
    document.addEventListener("click", (e) => {
      if (!e.target.closest(".sense-dd")) {
        document.querySelectorAll(".sense-dd-menu").forEach((m) => m.classList.add("hidden"));
      }
    });
  }
}

function refreshCustomSelect(sel) {
  if (!sel) return;
  let wrap = sel.nextElementSibling;
  if (!wrap || !wrap.classList.contains("sense-dd")) {
    wrap = document.createElement("div");
    wrap.className = "sense-dd" + (sel.classList.contains("flex-1") ? " flex-1 min-w-0" : "");
    sel.insertAdjacentElement("afterend", wrap);
  }
  const opts = Array.from(sel.options);
  const current = opts.find((o) => o.selected) || opts[0];
  const label = current ? current.textContent : "Select...";
  wrap.innerHTML = `
    <button type="button" class="sense-dd-btn">
      <span class="truncate">${label}</span>
      <span class="material-symbols-outlined text-[18px] text-[var(--deep)] shrink-0">expand_more</span>
    </button>
    <div class="sense-dd-menu hidden">
      ${opts.map((o) => `
        <button type="button" data-val="${o.value}" class="sense-dd-item ${o.selected ? "active" : ""}">
          <span class="truncate">${o.textContent}</span>
          ${o.selected ? `<span class="material-symbols-outlined text-[15px]">check</span>` : ""}
        </button>
      `).join("")}
    </div>
  `;
  const btn = wrap.querySelector(".sense-dd-btn");
  const menu = wrap.querySelector(".sense-dd-menu");
  btn.addEventListener("click", (e) => {
    e.stopPropagation();
    const wasHidden = menu.classList.contains("hidden");
    document.querySelectorAll(".sense-dd-menu").forEach((m) => m.classList.add("hidden"));
    if (wasHidden) menu.classList.remove("hidden");
  });
  wrap.querySelectorAll(".sense-dd-item").forEach((item) => {
    item.addEventListener("click", (e) => {
      e.stopPropagation();
      sel.value = item.dataset.val;
      menu.classList.add("hidden");
      refreshCustomSelect(sel);
      sel.dispatchEvent(new Event("change", { bubbles: true }));
    });
  });
}
