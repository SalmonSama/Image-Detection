let appOverview = null;
let testImages = [];
let currentTestIdx = 0;
let charts = {};
let videoPollTimer = null;
let webcamStream = null;
let webcamLiveActive = false;
let webcamInferenceBusy = false;
let webcamRafId = null;
let webcamTracks = [];
let webcamProbeCanvas = null;
let webcamSocket = null;
let webcamWsPending = null;
let webcamAiFpsEma = 0;
let webcamRenderFrames = 0;
let webcamRenderLastSec = 0;
let webcamLatestCount = 0;
let webcamLastError = "";
let selectedCustomVideo = null;
let API_BASE = "";

const API_STORAGE_KEY = "PEOPLE_DET_API_BASE";

function normalizeApiBase(raw) {
  const s = (raw || "").trim();
  if (!s) return "";
  return s.replace(/\/+$/, "");
}

function resolveApiBase() {
  const params = new URLSearchParams(window.location.search);
  const queryApi = params.get("api");
  if (queryApi !== null) {
    const cleaned = normalizeApiBase(queryApi);
    if (cleaned) {
      try { localStorage.setItem(API_STORAGE_KEY, cleaned); } catch {}
      return cleaned;
    }
    try { localStorage.removeItem(API_STORAGE_KEY); } catch {}
    return "";
  }
  const cfg = normalizeApiBase(window.__API_BASE__);
  if (cfg) return cfg;
  try {
    const saved = normalizeApiBase(localStorage.getItem(API_STORAGE_KEY));
    if (saved) return saved;
  } catch {}
  return "";
}

function apiUrl(path) {
  if (!path) return "";
  if (/^https?:\/\//i.test(path) || path.startsWith("data:") || path.startsWith("blob:")) {
    return path;
  }
  const normalized = path.startsWith("/") ? path : "/" + path;
  return API_BASE ? API_BASE + normalized : normalized;
}

function setBackendBadge(status, text, hint = "") {
  const badge = $("backendStatusBadge");
  if (!badge) return;
  badge.classList.remove("online", "offline");
  if (status === "online") badge.classList.add("online");
  if (status === "offline") badge.classList.add("offline");
  badge.textContent = text;
  if (hint && $("backendHint")) $("backendHint").textContent = hint;
}

async function checkBackendHealth() {
  setBackendBadge("checking", "Checking...");
  try {
    const res = await fetch(apiUrl("/api/health"), { cache: "no-store" });
    if (!res.ok) throw new Error("HTTP " + res.status);
    const j = await res.json();
    setBackendBadge(
      "online",
      `🟢 ${j.engine || "Online"}`,
      API_BASE ? `Connected: ${API_BASE}` : "Connected to Local Backend (same-origin)"
    );
    return true;
  } catch {
    const hint = API_BASE
      ? `Cannot reach ${API_BASE} (verify the tunnel/backend is running)`
      : "If hosted on Vercel, enter your Cloudflare Tunnel or HF Space URL above and click Connect";
    setBackendBadge("offline", "🔴 Offline", hint);
    return false;
  }
}

function $(id) { return document.getElementById(id); }

function getControls() {
  const modelKey = $("modelSelect").value || "best_pt";
  const opt = $("modelSelect").selectedOptions[0];
  const isOnnx = opt && opt.dataset.onnx === "true";
  const imgsz = isOnnx ? Number(opt.dataset.imgsz || 640) : Number($("imgszSelect").value || 640);
  return {
    model: modelKey,
    conf: Number($("confSlider").value),
    iou: Number($("iouSlider").value),
    imgsz,
    tiled: $("tiledToggle").checked,
    crowd_alert: Number($("crowdSlider").value),
    box_thickness: Number($("thicknessSlider").value),
    show_labels: $("showLabelsToggle").checked,
    show_conf: $("showConfToggle").checked,
  };
}

function kpiHtml(label, value, sub = "", accent = "") {
  return `<div class="kpi ${accent}"><div class="kpi-label">${label}</div><div class="kpi-val">${value}</div><div class="kpi-sub">${sub}</div></div>`;
}

function destroyChart(key) {
  if (charts[key]) {
    charts[key].destroy();
    delete charts[key];
  }
}

function bindControls() {
  const sliders = [
    ["confSlider", "confVal", v => Number(v).toFixed(2)],
    ["iouSlider", "iouVal", v => Number(v).toFixed(2)],
    ["crowdSlider", "crowdVal", v => v],
    ["thicknessSlider", "thicknessVal", v => v],
  ];
  for (const [id, outId, fmt] of sliders) {
    $(id).addEventListener("input", () => { $(outId).textContent = fmt($(id).value); });
  }
  $("modelSelect").addEventListener("change", syncOnnxLock);

  document.querySelectorAll(".tab").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach(b => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"));
      btn.classList.add("active");
      $("tab-" + btn.dataset.tab).classList.add("active");
    });
  });

  // Video tab events
  $("customVideoInput").addEventListener("change", e => {
    const file = e.target.files[0];
    if (file) {
      selectedCustomVideo = file;
      $("customVideoName").textContent = `${file.name} (${(file.size / 1048576).toFixed(1)} MB)`;
      $("runCustomVideoBtn").hidden = false;
    }
  });
  $("runCustomVideoBtn").addEventListener("click", () => {
    if (selectedCustomVideo) startVideoJob({ file: selectedCustomVideo });
  });

  // Image & Webcam
  $("imageUploadInput").addEventListener("change", handleImageUploads);
  $("webcamStartBtn").addEventListener("click", startWebcam);
  $("webcamSnapBtn").addEventListener("click", saveWebcamSnapshot);
  $("webcamLiveBtn").addEventListener("click", toggleWebcamLive);
  $("webcamStopBtn").addEventListener("click", stopWebcam);

  // Test Explorer
  $("testPrevBtn").addEventListener("click", () => moveTest(-1));
  $("testNextBtn").addEventListener("click", () => moveTest(1));
  $("testRandBtn").addEventListener("click", () => {
    if (!testImages.length) return;
    currentTestIdx = Math.floor(Math.random() * testImages.length);
    $("testImageSelect").value = String(currentTestIdx);
    runTestCompare();
  });
  $("testImageSelect").addEventListener("change", () => {
    currentTestIdx = Number($("testImageSelect").value);
    runTestCompare();
  });
  $("testRunBtn").addEventListener("click", runTestCompare);
  $("batchPreviewBtn").addEventListener("click", runBatchPreview);

  // Gallery
  $("gallerySplitSelect").addEventListener("change", loadDatasetGallery);

  // Benchmark
  $("runBenchmarkBtn").addEventListener("click", runBenchmark);

  // Classification report split selector
  if ($("crSplitSelect")) {
    $("crSplitSelect").addEventListener("change", renderClassificationReports);
  }

  // Backend Connection controls (Vercel + Tunnel / HF Space)
  if ($("apiConnectBtn")) {
    $("apiConnectBtn").addEventListener("click", async () => {
      API_BASE = normalizeApiBase($("apiBaseInput").value);
      try {
        if (API_BASE) localStorage.setItem(API_STORAGE_KEY, API_BASE);
        else localStorage.removeItem(API_STORAGE_KEY);
      } catch {}
      await loadAppData();
    });
  }
  if ($("apiResetBtn")) {
    $("apiResetBtn").addEventListener("click", async () => {
      $("apiBaseInput").value = "";
      API_BASE = "";
      try { localStorage.removeItem(API_STORAGE_KEY); } catch {}
      await loadAppData();
    });
  }
}

function syncOnnxLock() {
  const opt = $("modelSelect").selectedOptions[0];
  if (!opt) return;
  const isOnnx = opt.dataset.onnx === "true";
  if (isOnnx) {
    const fixed = opt.dataset.imgsz || "640";
    $("imgszSelect").value = String(fixed);
    $("imgszSelect").disabled = true;
    $("imgszHint").textContent = `ONNX input size is fixed at ${fixed}×${fixed}`;
  } else {
    $("imgszSelect").disabled = false;
    $("imgszHint").textContent = "";
  }
}

async function loadAppData() {
  const healthy = await checkBackendHealth();
  if (!healthy) {
    $("winnerSidebarCard").innerHTML =
      `⚠️ Backend not connected<br/><small>Enter your Cloudflare Tunnel or Hugging Face Space URL in <b>Backend Connection</b></small>`;
    $("projectVideosGrid").innerHTML =
      `<div class="card">⚠️ Cannot connect to the Rust backend. Enter the backend URL in <strong>Backend Connection</strong> on the left or start the local server.</div>`;
    return;
  }

  const [ovRes, tiRes] = await Promise.all([
    fetch(apiUrl("/api/overview")),
    fetch(apiUrl("/api/test-images")),
  ]);
  appOverview = await ovRes.json();
  const tiData = await tiRes.json();
  testImages = tiData.images || [];

  // Populate models
  const sel = $("modelSelect");
  sel.innerHTML = "";
  for (const m of appOverview.models || []) {
    const o = document.createElement("option");
    o.value = m.key;
    o.textContent = m.label;
    o.dataset.onnx = m.is_onnx ? "true" : "false";
    if (m.imgsz) o.dataset.imgsz = String(m.imgsz);
    sel.appendChild(o);
  }
  const winImgsz = appOverview.experiments?.winner_imgsz || 640;
  if ([...$("imgszSelect").options].some(o => Number(o.value) === Number(winImgsz))) {
    $("imgszSelect").value = String(winImgsz);
  }
  syncOnnxLock();

  if (appOverview.experiments) {
    const ex = appOverview.experiments;
    $("winnerSidebarCard").innerHTML =
      `🏆 <strong>${ex.winner_name}</strong><br/>` +
      `imgsz: <b>${ex.winner_imgsz}px</b><br/>` +
      `Val mAP50: <b>${ex.winner_val.map50.toFixed(4)}</b> | R: <b>${ex.winner_val.recall.toFixed(4)}</b><br/>` +
      `Test mAP50: <b>${ex.winner_test.map50.toFixed(4)}</b>`;
  }

  renderProjectVideos();
  renderDatasetSection();
  renderTrainingSection();
  renderExportSection();

  // Populate Test Set Explorer
  const tSel = $("testImageSelect");
  tSel.innerHTML = testImages
    .map((n, i) => `<option value="${i}">[${i + 1}/${testImages.length}] ${n}</option>`)
    .join("");
  if (testImages.length) {
    currentTestIdx = 0;
    runTestCompare();
  }
  loadDatasetGallery();
}

async function init() {
  bindControls();
  API_BASE = resolveApiBase();
  if ($("apiBaseInput")) $("apiBaseInput").value = API_BASE;
  await loadAppData();
}

/* ================= VIDEO DETECTION ================= */
function renderProjectVideos() {
  const grid = $("projectVideosGrid");
  const vids = appOverview.project_videos || [];
  if (!vids.length) {
    grid.innerHTML = `<div class="card">No video files found in the <code>video/</code> folder</div>`;
    return;
  }
  grid.innerHTML = vids
    .map(v => `
      <div class="video-card">
        <div class="video-card-meta">
          <strong>🎞️ ${v.name}</strong>
          <span class="muted">${v.size_mb.toFixed(2)} MB</span>
        </div>
        <video src="${apiUrl(v.url)}" controls preload="metadata"></video>
        <div class="btn-row">
          <button class="btn btn-primary" onclick="startVideoJob({projectVideo: '${v.name}'})">🚀 Detect People</button>
          <button class="btn btn-secondary" onclick="startVideoJob({projectVideo: '${v.name}', forceTiled: true})">🔭 High-Recall CCTV</button>
        </div>
      </div>
    `)
    .join("");
}

window.startVideoJob = async function ({ projectVideo = null, file = null, forceTiled = false }) {
  const c = getControls();
  const fd = new FormData();
  if (file) fd.append("file", file);
  if (projectVideo) fd.append("project_video", projectVideo);
  fd.append("model", c.model);
  fd.append("conf", String(forceTiled ? Math.min(c.conf, 0.22) : c.conf));
  fd.append("iou", String(c.iou));
  fd.append("imgsz", String(c.imgsz));
  fd.append("stride", $("strideSelect").value);
  fd.append("tiled", forceTiled || c.tiled ? "true" : "false");
  fd.append("crowd_alert", String(c.crowd_alert));
  fd.append("box_thickness", String(c.box_thickness));
  fd.append("show_labels", c.show_labels ? "true" : "false");
  fd.append("show_conf", c.show_conf ? "true" : "false");

  const box = $("videoProgressBox");
  box.hidden = false;
  box.classList.remove("success", "error");
  $("videoProgressTitle").textContent = `Processing ${projectVideo || file.name}${forceTiled ? " (High-Recall CCTV)" : ""}...`;
  $("videoProgressPct").textContent = "1%";
  $("videoProgressFill").style.width = "1%";
  $("videoProgressMsg").textContent = "Submitting job to Rust backend...";

  if (videoPollTimer) clearInterval(videoPollTimer);
  const res = await fetch(apiUrl("/api/video/process"), { method: "POST", body: fd });
  const data = await res.json();
  if (!data.ok) {
    box.classList.add("error");
    $("videoProgressTitle").textContent = "❌ Failed to start job";
    $("videoProgressMsg").textContent = data.error || "Unknown error";
    return;
  }
  pollVideoJob(data.job_id);
};

function pollVideoJob(jobId) {
  let missCount = 0;
  videoPollTimer = setInterval(async () => {
    try {
      const res = await fetch(apiUrl(`/api/video/job/${jobId}?t=${Date.now()}`));
      if (!res.ok) {
        missCount += 1;
        if (missCount > 15) {
          clearInterval(videoPollTimer);
          $("videoProgressBox").classList.add("error");
          $("videoProgressTitle").textContent = "❌ Job status not found";
          $("videoProgressMsg").textContent = "Unable to read status from the server. Please try again.";
        }
        return;
      }
      missCount = 0;
      const j = await res.json();
      const pct = Math.round((j.pct || 0) * 100);
      $("videoProgressPct").textContent = `${pct}%`;
      $("videoProgressFill").style.width = `${pct}%`;
      $("videoProgressMsg").textContent = j.message || "";

      if (j.state === "done") {
        clearInterval(videoPollTimer);
        $("videoProgressBox").classList.remove("error");
        $("videoProgressBox").classList.add("success");
        $("videoProgressTitle").textContent = `✅ Completed: ${j.source_name}`;
        renderVideoResult(j);
      } else if (j.state === "error") {
        clearInterval(videoPollTimer);
        $("videoProgressBox").classList.remove("success");
        $("videoProgressBox").classList.add("error");
        $("videoProgressTitle").textContent = "❌ Video processing error";
        $("videoProgressMsg").textContent = j.message || "An error occurred while processing the video";
      }
    } catch (err) {
      console.error("pollVideoJob transient error:", err);
    }
  }, 600);
}

function renderVideoResult(j) {
  $("videoResultBox").hidden = false;
  $("videoKpis").innerHTML = [
    kpiHtml("Peak People", String(j.peak_people), j.source_name, ""),
    kpiHtml("Avg People", String(Math.round(Number(j.avg_people))), `${j.total_frames} frames total`, "purple"),
    kpiHtml("Avg Latency", `${Number(j.avg_latency_ms).toFixed(1)} ms`, `imgsz=${j.imgsz_used}${j.tiled ? " • Tiled" : ""}`, "sky"),
    kpiHtml("Effective FPS", Number(j.effective_fps).toFixed(1), `Stride=${j.frame_stride}`, "emerald"),
  ].join("");

  $("videoResultPlayer").src = apiUrl(j.video_url);
  $("downloadVideoBtn").href = apiUrl(j.video_url);
  $("downloadVideoCsvBtn").href = apiUrl(j.csv_url);

  if (window.Chart && Array.isArray(j.frame_counts)) {
    destroyChart("videoTimeline");
    charts.videoTimeline = new Chart($("videoTimelineChart"), {
      type: "line",
      data: {
        labels: j.frame_counts.map(r => r.time_sec + "s"),
        datasets: [{
          label: "Detected People",
          data: j.frame_counts.map(r => r.count),
          borderColor: "#ea580c",
          backgroundColor: "rgba(234,88,12,0.18)",
          fill: true,
          tension: 0.25,
          pointRadius: 0,
        }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: { y: { beginAtZero: true } },
      },
    });
  }
  $("videoResultBox").scrollIntoView({ behavior: "smooth", block: "start" });
}

/* ================= IMAGE & WEBCAM ================= */
async function predictBlob(blob, filename) {
  const c = getControls();
  const fd = new FormData();
  fd.append("file", blob, filename);
  fd.append("model", c.model);
  fd.append("conf", String(c.conf));
  fd.append("iou", String(c.iou));
  fd.append("imgsz", String(c.imgsz));
  fd.append("tiled", c.tiled ? "true" : "false");
  fd.append("crowd_alert", String(c.crowd_alert));
  fd.append("box_thickness", String(c.box_thickness));
  fd.append("show_labels", c.show_labels ? "true" : "false");
  fd.append("show_conf", c.show_conf ? "true" : "false");
  const res = await fetch(apiUrl("/api/predict/image"), { method: "POST", body: fd });
  return await res.json();
}

async function handleImageUploads(e) {
  const files = [...e.target.files];
  if (!files.length) return;
  const container = $("imageResultsContainer");
  container.innerHTML = `<div class="note">Processing ${files.length} image(s)...</div>`;

  const blocks = [];
  for (const file of files) {
    const origUrl = URL.createObjectURL(file);
    const data = await predictBlob(file, file.name);
    if (!data.ok) {
      blocks.push(`<div class="alert-banner">Error (${file.name}): ${data.error}</div>`);
      continue;
    }
    const predUrl = `data:image/png;base64,${data.annotated_b64}`;
    const alertHtml = data.crowd_alert
      ? `<div class="alert-banner">⚠️ Crowd Alert: ${data.count} people detected in ${file.name}</div>`
      : "";
    const rows = (data.detections || [])
      .map(d => `<tr><td>#${d.id}</td><td>${d.class_name}</td><td>${(d.confidence * 100).toFixed(1)}%</td><td>[${d.bbox.join(", ")}]</td><td>${d.width_px.toFixed(0)}×${d.height_px.toFixed(0)}</td><td>${d.area_pct}%</td></tr>`)
      .join("");
    const csvContent = "ID,Class,Confidence,x1,y1,x2,y2,AreaPct\n" +
      (data.detections || []).map(d => `${d.id},${d.class_name},${(d.confidence * 100).toFixed(1)},${d.bbox.join(",")},${d.area_pct}`).join("\n");
    const csvHref = "data:text/csv;charset=utf-8," + encodeURIComponent(csvContent);
    const jsonHref = "data:application/json;charset=utf-8," + encodeURIComponent(JSON.stringify(data.detections, null, 2));

    blocks.push(`
      <div class="card mt-1">
        ${alertHtml}
        <div class="kpi-grid cols-4">
          ${kpiHtml("People Count", String(data.count), file.name, "purple")}
          ${kpiHtml("Avg Confidence", `${(data.avg_conf * 100).toFixed(1)}%`, data.model_path, "emerald")}
          ${kpiHtml("Inference Time", `${data.inference_ms.toFixed(1)} ms`, `imgsz=${data.imgsz_used}${data.tiled ? " • Tiled" : ""}`, "sky")}
          ${kpiHtml("Status", data.crowd_alert ? "ALERT" : "Normal", `${data.width}×${data.height}`, data.crowd_alert ? "" : "emerald")}
        </div>
        <div class="grid-2">
          <div><strong>Original</strong><img src="${origUrl}" class="preview-img" /></div>
          <div><strong>Detected Output</strong><img src="${predUrl}" class="preview-img" /></div>
        </div>
        <div class="btn-row">
          <a class="btn btn-primary" href="${predUrl}" download="detected_${file.name}.png">⬇️ Download PNG</a>
          <a class="btn btn-secondary" href="${csvHref}" download="detections_${file.name}.csv">⬇️ Download CSV</a>
          <a class="btn btn-secondary" href="${jsonHref}" download="detections_${file.name}.json">⬇️ Download JSON</a>
        </div>
        ${rows ? `<div class="table-wrap mt-1"><table><thead><tr><th>ID</th><th>Class</th><th>Conf</th><th>BBox</th><th>W×H</th><th>Area %</th></tr></thead><tbody>${rows}</tbody></table></div>` : ""}
      </div>
    `);
  }
  container.innerHTML = blocks.join("");
}

function boxIoU(a, b) {
  const ix1 = Math.max(a[0], b[0]);
  const iy1 = Math.max(a[1], b[1]);
  const ix2 = Math.min(a[2], b[2]);
  const iy2 = Math.min(a[3], b[3]);
  const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
  const aa = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
  const bb = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
  const uni = aa + bb - inter;
  return uni > 0 ? inter / uni : 0;
}

function updateWebcamTracks(detections, imgW = 1, imgH = 1) {
  const now = performance.now();
  const usedTracks = new Set();

  for (const det of detections) {
    let bn = det.bbox_norm;
    if (!bn && Array.isArray(det.bbox) && imgW > 0 && imgH > 0) {
      bn = [
        Math.max(0, Math.min(1, det.bbox[0] / imgW)),
        Math.max(0, Math.min(1, det.bbox[1] / imgH)),
        Math.max(0, Math.min(1, det.bbox[2] / imgW)),
        Math.max(0, Math.min(1, det.bbox[3] / imgH)),
      ];
    }
    if (!bn) continue;
    let bestIdx = -1;
    let bestIou = 0.25;
    for (let i = 0; i < webcamTracks.length; i++) {
      if (usedTracks.has(i)) continue;
      const iou = boxIoU(bn, webcamTracks[i].target);
      if (iou > bestIou) {
        bestIou = iou;
        bestIdx = i;
      }
    }
    if (bestIdx >= 0) {
      usedTracks.add(bestIdx);
      const t = webcamTracks[bestIdx];
      t.target = [...bn];
      t.confidence = det.confidence;
      t.class_name = det.class_name;
      t.id = det.id;
      t.lastSeen = now;
    } else {
      webcamTracks.push({
        id: det.id,
        class_name: det.class_name,
        confidence: det.confidence,
        current: [...bn],
        target: [...bn],
        lastSeen: now,
      });
    }
  }

  // Hold tracks briefly (650ms) so network jitter never makes boxes blink off
  webcamTracks = webcamTracks.filter(t => (now - t.lastSeen) < 650);
}

function getContainedVideoRect(video, elemW, elemH) {
  const vw = video.videoWidth || elemW;
  const vh = video.videoHeight || elemH;
  const videoAR = vw / vh;
  const elemAR = elemW / elemH;
  if (videoAR > elemAR) {
    const drawW = elemW;
    const drawH = elemW / videoAR;
    return { offsetX: 0, offsetY: (elemH - drawH) / 2, drawW, drawH };
  }
  const drawH = elemH;
  const drawW = elemH * videoAR;
  return { offsetX: (elemW - drawW) / 2, offsetY: 0, drawW, drawH };
}

function drawBoxesOnCanvas(ctx, drawW, drawH, mirrored, controls, tracks, offsetX = 0, offsetY = 0) {
  const colors = ["#ea580c", "#7c3aed"];
  const lineW = Math.max(2, controls.box_thickness);
  const fontSize = Math.max(12, Math.min(18, Math.round(drawW / 55)));
  ctx.font = `700 ${fontSize}px "Segoe UI", system-ui, sans-serif`;
  ctx.textBaseline = "middle";

  tracks.forEach((t, idx) => {
    const [nx1, ny1, nx2, ny2] = t.current;
    let x1 = offsetX + nx1 * drawW;
    let x2 = offsetX + nx2 * drawW;
    const y1 = offsetY + ny1 * drawH;
    const y2 = offsetY + ny2 * drawH;
    if (mirrored) {
      const mx1 = offsetX + drawW - nx2 * drawW;
      const mx2 = offsetX + drawW - nx1 * drawW;
      x1 = mx1;
      x2 = mx2;
    }
    const bw = Math.max(1, x2 - x1);
    const bh = Math.max(1, y2 - y1);
    const color = colors[idx % colors.length];

    ctx.lineWidth = lineW;
    ctx.strokeStyle = color;
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(x1, y1, bw, bh, 6);
    else ctx.rect(x1, y1, bw, bh);
    ctx.stroke();

    if (controls.show_labels) {
      const label = controls.show_conf
        ? `#${t.id} ${t.class_name} ${Math.round(t.confidence * 100)}%`
        : `#${t.id} ${t.class_name}`;
      const padX = 8;
      const pillH = fontSize + 10;
      const textW = ctx.measureText(label).width;
      const pillW = textW + padX * 2;
      const py = y1 - pillH >= offsetY ? y1 - pillH : y1 + 2;
      const px = Math.max(offsetX, Math.min(offsetX + drawW - pillW, x1));
      ctx.fillStyle = color;
      ctx.beginPath();
      if (ctx.roundRect) ctx.roundRect(px, py, pillW, pillH, 5);
      else ctx.rect(px, py, pillW, pillH);
      ctx.fill();
      ctx.fillStyle = "#ffffff";
      ctx.fillText(label, px + padX, py + pillH / 2);
    }
  });
}

function wsUrl(path) {
  const httpFull = apiUrl(path);
  if (/^https:\/\//i.test(httpFull)) return httpFull.replace(/^https:\/\//i, "wss://");
  if (/^http:\/\//i.test(httpFull)) return httpFull.replace(/^http:\/\//i, "ws://");
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${window.location.host}${httpFull.startsWith("/") ? httpFull : "/" + httpFull}`;
}

function connectWebcamSocket() {
  if (webcamSocket && (webcamSocket.readyState === WebSocket.OPEN || webcamSocket.readyState === WebSocket.CONNECTING)) {
    return;
  }
  try {
    const ws = new WebSocket(wsUrl("/ws/webcam"));
    ws.onopen = () => {
      if ($("hudConn")) $("hudConn").textContent = "WS Live";
    };
    ws.onmessage = ev => {
      if (webcamWsPending) {
        const cb = webcamWsPending;
        webcamWsPending = null;
        try { cb.resolve(JSON.parse(ev.data)); } catch (e) { cb.reject(e); }
      }
    };
    ws.onerror = () => {
      if (webcamWsPending) {
        const cb = webcamWsPending;
        webcamWsPending = null;
        cb.reject(new Error("ws error"));
      }
    };
    ws.onclose = () => {
      if ($("hudConn")) $("hudConn").textContent = "HTTP";
      if (webcamWsPending) {
        const cb = webcamWsPending;
        webcamWsPending = null;
        cb.reject(new Error("ws closed"));
      }
      webcamSocket = null;
    };
    webcamSocket = ws;
  } catch {
    webcamSocket = null;
  }
}

function sendFrameOverWs(payload, timeoutMs = 4000) {
  return new Promise((resolve, reject) => {
    if (!webcamSocket || webcamSocket.readyState !== WebSocket.OPEN) {
      reject(new Error("ws not open"));
      return;
    }
    const timer = setTimeout(() => {
      if (webcamWsPending) {
        webcamWsPending = null;
        reject(new Error("ws timeout"));
      }
    }, timeoutMs);
    webcamWsPending = {
      resolve: v => { clearTimeout(timer); resolve(v); },
      reject: e => { clearTimeout(timer); reject(e); },
    };
    webcamSocket.send(JSON.stringify(payload));
  });
}

function renderWebcamSingleCanvasLoop(ts) {
  if (!webcamStream) {
    webcamRafId = null;
    return;
  }
  const video = $("webcamVideo");
  const canvas = $("webcamCanvas");
  const stage = $("webcamStage");

  if (video.videoWidth > 0 && video.videoHeight > 0 && canvas) {
    if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
    }
    const ctx = canvas.getContext("2d");
    const mirrored = $("webcamMirrorToggle") ? $("webcamMirrorToggle").checked : true;

    // 1. Draw live webcam video frame straight onto the single canvas
    ctx.save();
    if (mirrored) {
      ctx.translate(canvas.width, 0);
      ctx.scale(-1, 1);
    }
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    ctx.restore();

    // 2. Smoothly interpolate tracked bounding boxes (hold 700ms to prevent flicker)
    const now = performance.now();
    webcamTracks = webcamTracks.filter(t => (now - t.lastSeen) < 700);
    const lerpFactor = 0.42;
    for (const t of webcamTracks) {
      for (let k = 0; k < 4; k++) {
        t.current[k] += (t.target[k] - t.current[k]) * lerpFactor;
      }
    }

    // 3. Draw boxes & labels on the EXACT same canvas (zero z-index / alignment bugs!)
    const c = getControls();
    drawBoxesOnCanvas(ctx, canvas.width, canvas.height, mirrored, c, webcamTracks, 0, 0);
    stage.classList.toggle("alert", webcamLatestCount >= c.crowd_alert);
  }

  webcamRenderFrames += 1;
  if (!webcamRenderLastSec) webcamRenderLastSec = ts;
  if (ts - webcamRenderLastSec >= 1000) {
    const rFps = Math.round((webcamRenderFrames * 1000) / (ts - webcamRenderLastSec));
    if ($("hudRenderFps")) $("hudRenderFps").textContent = `Canvas: ${rFps} FPS`;
    webcamRenderFrames = 0;
    webcamRenderLastSec = ts;
  }

  webcamRafId = requestAnimationFrame(renderWebcamSingleCanvasLoop);
}

async function runWebcamInferenceLoop() {
  if (!webcamProbeCanvas) webcamProbeCanvas = document.createElement("canvas");
  while (webcamLiveActive && webcamStream) {
    if (webcamInferenceBusy) {
      await new Promise(r => setTimeout(r, 8));
      continue;
    }
    const video = $("webcamVideo");
    if (!video.videoWidth || !video.videoHeight) {
      await new Promise(r => setTimeout(r, 25));
      continue;
    }
    webcamInferenceBusy = true;
    try {
      const c = getControls();
      const fastMode = $("webcamFastToggle") ? $("webcamFastToggle").checked : true;
      const useFastModel = fastMode && (c.model === "best_pt" || c.model === "best_fast");
      const activeModel = useFastModel ? "best_fast" : c.model;
      const targetImgsz = fastMode ? 320 : c.imgsz;
      const probeW = fastMode ? 320 : Math.min(640, video.videoWidth);
      const probeH = Math.max(180, Math.round((video.videoHeight / video.videoWidth) * probeW));

      webcamProbeCanvas.width = probeW;
      webcamProbeCanvas.height = probeH;
      webcamProbeCanvas.getContext("2d").drawImage(video, 0, 0, probeW, probeH);

      const tReq = performance.now();
      let data = null;

      if (webcamSocket && webcamSocket.readyState === WebSocket.OPEN) {
        const dataUrl = webcamProbeCanvas.toDataURL("image/jpeg", fastMode ? 0.55 : 0.72);
        const image_b64 = dataUrl.split(",", 2)[1];
        try {
          data = await sendFrameOverWs({
            image_b64,
            model: activeModel,
            conf: c.conf,
            iou: c.iou,
            imgsz: targetImgsz,
            crowd_alert: c.crowd_alert,
          });
          if ($("hudConn")) $("hudConn").textContent = "WS Live";
        } catch {
          data = null;
        }
      }

      if (!data) {
        connectWebcamSocket();
        const blob = await new Promise(res => webcamProbeCanvas.toBlob(res, "image/jpeg", fastMode ? 0.55 : 0.72));
        if (!blob) continue;
        const fd = new FormData();
        fd.append("file", blob, "probe.jpg");
        fd.append("model", activeModel);
        fd.append("conf", String(c.conf));
        fd.append("iou", String(c.iou));
        fd.append("imgsz", String(targetImgsz));
        fd.append("tiled", "false");
        fd.append("crowd_alert", String(c.crowd_alert));
        fd.append("return_image", "false");
        const res = await fetch(apiUrl("/api/predict/image"), { method: "POST", body: fd });
        if (res.ok) {
          data = await res.json();
          if ($("hudConn")) $("hudConn").textContent = "HTTP";
        }
      }

      if (data && data.ok) {
        const rtt = performance.now() - tReq;
        const instFps = rtt > 0 ? 1000 / rtt : 0;
        webcamAiFpsEma = webcamAiFpsEma ? (webcamAiFpsEma * 0.7 + instFps * 0.3) : instFps;
        webcamLatestCount = data.count;
        webcamLastError = "";
        updateWebcamTracks(data.detections || [], data.width, data.height);

        $("hudCount").textContent = `People: ${data.count}`;
        $("hudAiFps").textContent = `AI: ${webcamAiFpsEma.toFixed(1)} FPS`;
        $("hudLatency").textContent = `${data.inference_ms.toFixed(0)} ms (${data.imgsz_used}px)`;
        $("webcamStats").textContent =
          `Model: ${data.model_path} • Avg Conf: ${(data.avg_conf * 100).toFixed(0)}% • Round-trip: ${rtt.toFixed(0)} ms`;
      } else if (data && !data.ok) {
        webcamLastError = data.error || "inference failed";
        $("webcamStats").textContent = `⚠️ Error: ${webcamLastError}`;
        await new Promise(r => setTimeout(r, 150));
      }
    } catch (err) {
      console.error("webcam inference error:", err);
      await new Promise(r => setTimeout(r, 120));
    } finally {
      webcamInferenceBusy = false;
    }
  }
}

async function startWebcam() {
  try {
    webcamStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 960 }, height: { ideal: 540 }, frameRate: { ideal: 30, max: 60 } },
      audio: false,
    });
    const video = $("webcamVideo");
    video.srcObject = webcamStream;
    await video.play();
    $("webcamArea").hidden = false;
    $("webcamStartBtn").hidden = true;
    $("webcamLiveBtn").hidden = false;
    $("webcamSnapBtn").hidden = false;
    $("webcamStopBtn").hidden = false;
    $("webcamFastWrap").hidden = false;
    $("webcamMirrorWrap").hidden = false;

    webcamTracks = [];
    webcamAiFpsEma = 0;
    webcamRenderFrames = 0;
    webcamRenderLastSec = 0;
    webcamLatestCount = 0;
    webcamLiveActive = true;
    $("webcamLiveBtn").textContent = "⏸️ Pause AI";

    connectWebcamSocket();
    if (webcamRafId) cancelAnimationFrame(webcamRafId);
    webcamRafId = requestAnimationFrame(renderWebcamSingleCanvasLoop);
    runWebcamInferenceLoop();
  } catch (err) {
    alert("Unable to access webcam: " + err.message);
  }
}

function saveWebcamSnapshot() {
  const canvas = $("webcamCanvas");
  if (!canvas || !canvas.width) return;
  const link = document.createElement("a");
  link.download = `webcam_people_${Date.now()}.png`;
  link.href = canvas.toDataURL("image/png");
  link.click();
}

function toggleWebcamLive() {
  webcamLiveActive = !webcamLiveActive;
  $("webcamLiveBtn").textContent = webcamLiveActive ? "⏸️ Pause AI" : "▶️ Resume AI";
  if (webcamLiveActive && webcamStream) {
    connectWebcamSocket();
    runWebcamInferenceLoop();
  }
}

function stopWebcam() {
  webcamLiveActive = false;
  webcamTracks = [];
  if (webcamSocket) {
    try { webcamSocket.close(); } catch {}
    webcamSocket = null;
  }
  webcamWsPending = null;
  if (webcamRafId) {
    cancelAnimationFrame(webcamRafId);
    webcamRafId = null;
  }
  if (webcamStream) {
    webcamStream.getTracks().forEach(t => t.stop());
    webcamStream = null;
  }
  $("webcamVideo").srcObject = null;
  $("webcamArea").hidden = true;
  $("webcamStartBtn").hidden = false;
  $("webcamLiveBtn").hidden = true;
  $("webcamSnapBtn").hidden = true;
  $("webcamStopBtn").hidden = true;
  $("webcamFastWrap").hidden = true;
  $("webcamMirrorWrap").hidden = true;
  $("webcamStage").classList.remove("alert");
}

/* ================= TEST SET EXPLORER ================= */
function moveTest(delta) {
  if (!testImages.length) return;
  currentTestIdx = (currentTestIdx + delta + testImages.length) % testImages.length;
  $("testImageSelect").value = String(currentTestIdx);
  runTestCompare();
}

async function runTestCompare() {
  if (!testImages.length) return;
  const c = getControls();
  const filename = testImages[currentTestIdx];
  const res = await fetch(apiUrl("/api/predict/test"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      filename,
      model: c.model,
      conf: c.conf,
      iou: c.iou,
      imgsz: c.imgsz,
      tiled: c.tiled,
      box_thickness: c.box_thickness,
      show_labels: c.show_labels,
      show_conf: c.show_conf,
    }),
  });
  const d = await res.json();
  if (!d.ok) return;
  $("testGtImg").src = `data:image/png;base64,${d.gt_b64}`;
  $("testPredImg").src = `data:image/png;base64,${d.pred_b64}`;
  const m = d.match;
  $("testKpis").innerHTML = [
    kpiHtml("Ground Truth", String(d.gt_count), "Roboflow", "emerald"),
    kpiHtml("Predicted", String(d.pred_count), `${d.inference_ms.toFixed(1)} ms`, ""),
    kpiHtml("TP", String(m.tp), "Matched", "emerald"),
    kpiHtml("FP / FN", `${m.fp} / ${m.fn}`, "Wrong / Missed", "purple"),
    kpiHtml("Precision", m.precision.toFixed(2), "IoU≥0.50", "sky"),
    kpiHtml("Recall / F1", `${m.recall.toFixed(2)} / ${m.f1.toFixed(2)}`, "Single img", "sky"),
  ].join("");
}

async function runBatchPreview() {
  const c = getControls();
  const grid = $("batchGrid");
  grid.innerHTML = `<div class="muted">Running batch preview on 6 images...</div>`;
  const subset = testImages.slice(0, 6);
  const cards = [];
  for (const filename of subset) {
    const res = await fetch(apiUrl("/api/predict/test"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ filename, model: c.model, conf: c.conf, iou: c.iou, imgsz: c.imgsz, tiled: c.tiled }),
    });
    const d = await res.json();
    if (d.ok) {
      cards.push(`<div class="gallery-item"><img src="data:image/png;base64,${d.pred_b64}" /><div class="gallery-caption">${filename} • Pred: ${d.pred_count} / GT: ${d.gt_count}</div></div>`);
    }
  }
  grid.innerHTML = cards.join("");
}

/* ================= DATASET OVERVIEW ================= */
function renderDatasetSection() {
  const ds = appOverview.dataset_stats;
  if (!ds) return;
  const tr = ds.splits.train, va = ds.splits.valid, te = ds.splits.test;
  $("heroPills").innerHTML =
    `<span class="pill">📊 People Dataset: ${ds.total_images} Images</span>` +
    `<span class="pill">Train ${tr.percent}% • Valid ${va.percent}% • Test ${te.percent}%</span>` +
    `<span class="pill">Class: Person (nc=${ds.nc})</span>` +
    `<a class="pill" href="${ds.source_url}" target="_blank" rel="noreferrer">🔗 Roboflow Universe v${ds.version}</a>`;

  $("datasetNote").innerHTML =
    `<b>${ds.name} (v${ds.version})</b> — <a href="${ds.source_url}" target="_blank">${ds.source_url}</a> | License: <b>${ds.license}</b> | ${ds.original_classes_note}`;

  $("datasetKpis").innerHTML = [
    kpiHtml("Total Images", String(ds.total_images), "416 × 416 px (Auto-Orient)", ""),
    kpiHtml("Active Classes", `${ds.nc} (Person)`, "From 5 original classes (4 dropped)", "purple"),
    kpiHtml("Annotations", ds.total_annotations.toLocaleString(), `Avg ${ds.avg_boxes_per_image} boxes/image`, "emerald"),
    kpiHtml("Augmentation", "None", "No augmentations applied", "sky"),
  ].join("");

  $("splitBar").innerHTML =
    `<div style="width:${tr.percent}%;background:#d97706">Train ${tr.percent}% (${tr.images})</div>` +
    `<div style="width:${va.percent}%;background:#0284c7">Valid ${va.percent}% (${va.images})</div>` +
    `<div style="width:${te.percent}%;background:#7c3aed">Test ${te.percent}% (${te.images})</div>`;

  $("splitKpis").innerHTML = [
    kpiHtml("TRAIN SET", `${tr.images} (${tr.percent}%)`, `${tr.annotations.toLocaleString()} annotations`, ""),
    kpiHtml("VALID SET", `${va.images} (${va.percent}%)`, `${va.annotations.toLocaleString()} annotations`, "sky"),
    kpiHtml("TEST SET", `${te.images} (${te.percent}%)`, `${te.annotations.toLocaleString()} annotations`, "purple"),
  ].join("");

  if (window.Chart) {
    destroyChart("splitDonut");
    charts.splitDonut = new Chart($("splitDonutChart"), {
      type: "doughnut",
      data: {
        labels: [`Train (${tr.percent}%)`, `Valid (${va.percent}%)`, `Test (${te.percent}%)`],
        datasets: [{ data: [tr.images, va.images, te.images], backgroundColor: ["#d97706", "#0284c7", "#7c3aed"] }],
      },
      options: { responsive: true, maintainAspectRatio: false },
    });

    const histEntries = Object.entries(ds.boxes_per_image_hist || {});
    destroyChart("bpiBar");
    charts.bpiBar = new Chart($("bpiBarChart"), {
      type: "bar",
      data: {
        labels: histEntries.map(([k]) => k),
        datasets: [{ label: "Images", data: histEntries.map(([, v]) => v), backgroundColor: "#ea580c" }],
      },
      options: { responsive: true, maintainAspectRatio: false },
    });
  }
}

async function loadDatasetGallery() {
  const split = $("gallerySplitSelect").value || "train";
  const res = await fetch(apiUrl(`/api/gallery?split=${split}&limit=9`));
  const data = await res.json();
  $("datasetGalleryGrid").innerHTML = (data.items || [])
    .map(it => `<div class="gallery-item"><img src="${apiUrl(it.url)}" loading="lazy" /><div class="gallery-caption">${it.name} • ${it.gt_count} Person</div></div>`)
    .join("");
}

/* ================= TRAINING & TUNING ================= */
async function renderTrainingSection() {
  const ex = appOverview.experiments;
  if (!ex) return;
  $("winnerBanner").innerHTML =
    `🏆 <b>Winning Model:</b> <code>${ex.winner_name}</code> (${ex.winner_label}) • Base: <code>${ex.base_model}</code> • imgsz: <code>${ex.winner_imgsz}px</code>`;

  $("trainKpis").innerHTML = [
    kpiHtml("Val mAP@0.5", ex.winner_val.map50.toFixed(4), `mAP@0.5:0.95 = ${ex.winner_val.map50_95.toFixed(4)}`, ""),
    kpiHtml("Val P / R / F1", `${ex.winner_val.precision.toFixed(2)} / ${ex.winner_val.recall.toFixed(2)} / ${ex.winner_val.f1.toFixed(2)}`, `${ex.winner_val.inference_ms.toFixed(1)} ms/img`, "purple"),
    kpiHtml("Test mAP@0.5", ex.winner_test.map50.toFixed(4), `mAP@0.5:0.95 = ${ex.winner_test.map50_95.toFixed(4)}`, "emerald"),
    kpiHtml("Test P / R / F1", `${ex.winner_test.precision.toFixed(2)} / ${ex.winner_test.recall.toFixed(2)} / ${ex.winner_test.f1.toFixed(2)}`, "57 test images", "sky"),
  ].join("");

  const thead = `<thead><tr><th>Win</th><th>Experiment</th><th>Base</th><th>imgsz</th><th>Ep</th><th>Freeze</th><th>Opt</th><th>Val P</th><th>Val R</th><th>Val F1</th><th>Val mAP50</th><th>Val 50-95</th><th>Test mAP50</th><th>Test R</th><th>Speed</th><th>Video Avg</th></tr></thead>`;
  const tbody = (ex.experiments || []).map(r => {
    const win = r.name === ex.winner_name;
    return `<tr class="${win ? "winner-row" : ""}"><td>${win ? "🏆" : ""}</td><td>${r.label}</td><td>${r.base_model || "yolo26n.pt"}</td><td>${r.imgsz}</td><td>${r.epochs}</td><td>${r.freeze ?? 0}</td><td>${r.optimizer}</td><td>${r.val.precision.toFixed(3)}</td><td>${r.val.recall.toFixed(3)}</td><td>${r.val.f1.toFixed(3)}</td><td>${r.val.map50.toFixed(3)}</td><td>${r.val.map50_95.toFixed(3)}</td><td>${r.test.map50.toFixed(3)}</td><td>${r.test.recall.toFixed(3)}</td><td>${r.val.inference_ms.toFixed(1)}ms</td><td>${r.video_avg_detections ?? "-"}</td></tr>`;
  }).join("");
  $("experimentsTable").innerHTML = thead + `<tbody>${tbody}</tbody>`;
  renderClassificationReports();

  if (window.Chart) {
    destroyChart("expCompare");
    const labels = (ex.experiments || []).map(r => r.name);
    charts.expCompare = new Chart($("expCompareChart"), {
      type: "bar",
      data: {
        labels,
        datasets: [
          { label: "Val mAP@0.5", data: ex.experiments.map(r => r.val.map50), backgroundColor: "#ea580c" },
          { label: "Val Recall", data: ex.experiments.map(r => r.val.recall), backgroundColor: "#10b981" },
          { label: "Test mAP@0.5", data: ex.experiments.map(r => r.test.map50), backgroundColor: "#7c3aed" },
        ],
      },
      options: { responsive: true, maintainAspectRatio: false, scales: { y: { min: 0, max: 1 } } },
    });

    if (appOverview.results_csv_url) {
      const csvText = await (await fetch(apiUrl(appOverview.results_csv_url))).text();
      const lines = csvText.trim().split(/\r?\n/);
      if (lines.length > 1) {
        const hdr = lines[0].split(",").map(s => s.trim());
        const idxOf = name => hdr.indexOf(name);
        const rows = lines.slice(1).map(l => l.split(",").map(Number));
        const ep = rows.map(r => r[idxOf("epoch")]);
        destroyChart("epochCurve");
        charts.epochCurve = new Chart($("epochCurveChart"), {
          type: "line",
          data: {
            labels: ep.map(e => `Ep ${e}`),
            datasets: [
              { label: "mAP50", data: rows.map(r => r[idxOf("metrics/mAP50(B)")]), borderColor: "#ea580c", tension: 0.25 },
              { label: "Recall", data: rows.map(r => r[idxOf("metrics/recall(B)")]), borderColor: "#10b981", tension: 0.25 },
              { label: "Precision", data: rows.map(r => r[idxOf("metrics/precision(B)")]), borderColor: "#0284c7", tension: 0.25 },
              { label: "mAP50-95", data: rows.map(r => r[idxOf("metrics/mAP50-95(B)")]), borderColor: "#7c3aed", tension: 0.25 },
            ],
          },
          options: { responsive: true, maintainAspectRatio: false, scales: { y: { min: 0, max: 1 } } },
        });
      }
    }
  }

  const wanted = ["BoxF1_curve", "BoxP_curve", "BoxR_curve", "BoxPR_curve", "confusion_matrix", "results", "val_batch0_pred", "val_batch1_pred"];
  const findPlot = (list, stem) => (list || []).find(p => p.name.startsWith(stem + "."));
  const runPlots = wanted.map(s => findPlot(appOverview.best_run_plots, s)).filter(Boolean);
  $("bestRunPlotsGrid").innerHTML = runPlots
    .map(p => `<div class="gallery-item"><img src="${apiUrl(p.url)}" /><div class="gallery-caption"><b>${p.name}</b></div></div>`)
    .join("");

  const testPlots = ["confusion_matrix", "BoxPR_curve", "BoxF1_curve", "val_batch0_pred"]
    .map(s => findPlot(appOverview.best_test_plots, s))
    .filter(Boolean);
  $("bestTestPlotsGrid").innerHTML = testPlots
    .map(p => `<div class="gallery-item"><img src="${apiUrl(p.url)}" /><div class="gallery-caption"><b>Test • ${p.name}</b></div></div>`)
    .join("");
}

function renderClassificationReports() {
  const grid = $("classificationReportsGrid");
  if (!grid || !appOverview || !appOverview.experiments) return;
  const ex = appOverview.experiments;
  const split = ($("crSplitSelect") && $("crSplitSelect").value) || "val";
  const cards = (ex.experiments || []).map(r => {
    const rep = r.classification_report && r.classification_report[split];
    const isWin = r.name === ex.winner_name;
    if (!rep) return "";
    const p = rep.person;
    const m = rep.macro_avg;
    const w = rep.weighted_avg;
    return `
      <div class="cr-card ${isWin ? "winner" : ""}">
        <div class="cr-head">
          <div>
            <div class="cr-title">${isWin ? "🏆 " : ""}${r.label}</div>
            <div class="cr-sub"><code>${r.name}</code> • ${r.base_model || "yolo26n.pt"} • imgsz=${r.imgsz}</div>
          </div>
          <div class="cr-badges">
            <span class="cr-pill tp">TP: ${rep.tp}</span>
            <span class="cr-pill fp">FP: ${rep.fp}</span>
            <span class="cr-pill fn">FN: ${rep.fn}</span>
          </div>
        </div>
        <table class="cr-table">
          <thead>
            <tr><th></th><th>precision</th><th>recall</th><th>f1-score</th><th>support</th></tr>
          </thead>
          <tbody>
            <tr><td>0 (Person)</td><td>${p.precision.toFixed(2)}</td><td>${p.recall.toFixed(2)}</td><td>${p.f1_score.toFixed(2)}</td><td>${p.support}</td></tr>
            <tr><td>background (FP)</td><td>-</td><td>-</td><td>-</td><td>${rep.background_fp}</td></tr>
            <tr class="cr-sep"><td>accuracy</td><td></td><td></td><td>${rep.accuracy.toFixed(2)}</td><td>${rep.accuracy_support}</td></tr>
            <tr class="cr-avg"><td>macro avg</td><td>${m.precision.toFixed(2)}</td><td>${m.recall.toFixed(2)}</td><td>${m.f1_score.toFixed(2)}</td><td>${m.support}</td></tr>
            <tr class="cr-avg"><td>weighted avg</td><td>${w.precision.toFixed(2)}</td><td>${w.recall.toFixed(2)}</td><td>${w.f1_score.toFixed(2)}</td><td>${w.support}</td></tr>
          </tbody>
        </table>
      </div>
    `;
  }).filter(Boolean);
  grid.innerHTML = cards.length
    ? cards.join("")
    : `<div class="muted small">Classification reports not generated yet. Run <code>python scripts/generate_classification_reports.py</code>.</div>`;
}

/* ================= EXPORT & BENCHMARK ================= */
function renderExportSection() {
  const pt = (appOverview.models || []).find(m => m.key === "best_pt");
  const onnx = (appOverview.models || []).find(m => m.key === "best_onnx");
  $("exportCards").innerHTML = `
    <div class="card">
      <h3>PyTorch Weights (models/best.pt)</h3>
      <p class="muted">File size: <b>${pt ? pt.size_mb.toFixed(2) : "-"} MB</b> • Flexible imgsz</p>
      <a class="btn btn-primary" href="${apiUrl('/models/best.pt')}" download="people_yolo26_best.pt">⬇️ Download best.pt</a>
    </div>
    <div class="card">
      <h3>Exported ONNX (models/best.onnx)</h3>
      <p class="muted">File size: <b>${onnx ? onnx.size_mb.toFixed(2) : "-"} MB</b> • Fixed imgsz=${appOverview.onnx_imgsz}px</p>
      <a class="btn btn-accent" href="${apiUrl('/models/best.onnx')}" download="people_yolo26_best.onnx">⬇️ Download best.onnx</a>
    </div>
  `;
}

async function runBenchmark() {
  $("benchmarkResult").innerHTML = `<div class="muted">Benchmarking PyTorch and ONNX latency on CPU...</div>`;
  const res = await fetch(apiUrl("/api/benchmark"), { method: "POST" });
  const data = await res.json();
  if (!data.ok) {
    $("benchmarkResult").innerHTML = `<div class="alert-banner">${data.error}</div>`;
    return;
  }
  const rows = data.results.map(r => `<tr><td>${r.format}</td><td><b>${r.avg_ms} ms</b></td><td>${r.min_ms} ms</td><td>${r.max_ms} ms</td><td>${r.size_mb} MB</td></tr>`).join("");
  $("benchmarkResult").innerHTML =
    `<p class="small muted">imgsz=${data.imgsz} • Sample: ${data.sample_image}</p>` +
    `<div class="table-wrap"><table><thead><tr><th>Format</th><th>Avg Latency</th><th>Min</th><th>Max</th><th>Size</th></tr></thead><tbody>${rows}</tbody></table></div>`;
}

window.addEventListener("DOMContentLoaded", init);
