use axum::{
    extract::{
        ws::{Message, WebSocket, WebSocketUpgrade},
        DefaultBodyLimit, Multipart, Path as AxumPath, Query, State,
    },
    http::{header, StatusCode},
    response::{Html, IntoResponse, Json, Response},
    routing::{get, post},
    Router,
};
use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    env,
    fs,
    path::{Path, PathBuf},
    process::Stdio,
};
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    process::{Child, ChildStdin, ChildStdout, Command},
    sync::{mpsc, oneshot},
};
use tower_http::{cors::CorsLayer, services::ServeDir};
use uuid::Uuid;

struct WorkerHandle {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl WorkerHandle {
    fn spawn(root: &Path) -> std::io::Result<Self> {
        let script = root.join("scripts").join("inference_worker.py");
        let mut child = Command::new("python")
            .arg("-u")
            .arg(script)
            .current_dir(root)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()?;
        let stdin = child.stdin.take().expect("worker stdin");
        let stdout = BufReader::new(child.stdout.take().expect("worker stdout"));
        Ok(Self {
            child,
            stdin,
            stdout,
        })
    }

    async fn kill(&mut self) {
        let _ = self.child.kill().await;
    }

    async fn call(&mut self, req: &mut Value) -> Result<Value, String> {
        let req_id = Uuid::new_v4().to_string();
        if let Some(obj) = req.as_object_mut() {
            obj.insert("req_id".to_string(), json!(req_id));
        }

        let mut line = serde_json::to_string(req).map_err(|e| e.to_string())?;
        line.push('\n');
        self.stdin
            .write_all(line.as_bytes())
            .await
            .map_err(|e| format!("worker write error: {e}"))?;
        self.stdin
            .flush()
            .await
            .map_err(|e| format!("worker flush error: {e}"))?;

        let mut resp_line = String::new();
        let n = self
            .stdout
            .read_line(&mut resp_line)
            .await
            .map_err(|e| format!("worker read error: {e}"))?;
        if n == 0 {
            return Err("worker exited unexpectedly".to_string());
        }
        let val = serde_json::from_str::<Value>(resp_line.trim())
            .map_err(|e| format!("worker invalid json: {e} | raw: {}", resp_line.trim()))?;

        // Verify strict request-response correlation
        let resp_id = val.get("req_id").and_then(|v| v.as_str()).unwrap_or("");
        if resp_id != req_id {
            return Err(format!("worker req_id mismatch: expected {req_id}, got {resp_id}"));
        }
        Ok(val)
    }
}

type WorkerMsg = (Value, oneshot::Sender<Result<Value, String>>);

fn spawn_worker_actor(root: PathBuf) -> mpsc::Sender<WorkerMsg> {
    let (tx, mut rx) = mpsc::channel::<WorkerMsg>(64);
    tokio::spawn(async move {
        let mut handle: Option<WorkerHandle> = match WorkerHandle::spawn(&root) {
            Ok(h) => {
                println!("[rust-web] persistent YOLO26 inference worker actor started");
                Some(h)
            }
            Err(e) => {
                eprintln!("[rust-web] warning: worker will start on first request: {e}");
                None
            }
        };

        while let Some((mut req, reply_tx)) = rx.recv().await {
            if handle.is_none() {
                match WorkerHandle::spawn(&root) {
                    Ok(h) => handle = Some(h),
                    Err(e) => {
                        let _ = reply_tx.send(Err(format!("worker spawn error: {e}")));
                        continue;
                    }
                }
            }

            let res = handle.as_mut().unwrap().call(&mut req).await;
            let final_res = match res {
                Ok(v) => Ok(v),
                Err(err) => {
                    eprintln!("[rust-web] restarting worker actor after error: {err}");
                    if let Some(mut old) = handle.take() {
                        old.kill().await;
                    }
                    match WorkerHandle::spawn(&root) {
                        Ok(mut h) => {
                            let retry = h.call(&mut req).await;
                            handle = Some(h);
                            retry
                        }
                        Err(e) => Err(format!("worker restart failed: {e}")),
                    }
                }
            };
            // Even if client disconnected and dropped reply_tx, the worker read already completed cleanly!
            let _ = reply_tx.send(final_res);
        }
    });
    tx
}

#[derive(Clone)]
struct AppState {
    root: PathBuf,
    worker_tx: mpsc::Sender<WorkerMsg>,
}

impl AppState {
    async fn call_worker(&self, req: Value) -> Result<Value, String> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.worker_tx
            .send((req, reply_tx))
            .await
            .map_err(|_| "worker actor closed".to_string())?;
        reply_rx
            .await
            .map_err(|_| "worker reply dropped".to_string())?
    }
}

fn resolve_app_root() -> PathBuf {
    if let Ok(env_root) = env::var("APP_ROOT") {
        let p = PathBuf::from(env_root);
        if p.exists() {
            return p;
        }
    }
    if let Ok(exe) = env::current_exe() {
        for anc in exe.ancestors() {
            if anc.join("dataset").exists() && anc.join("scripts").exists() {
                return anc.to_path_buf();
            }
        }
    }
    if let Ok(cwd) = env::current_dir() {
        if cwd.join("dataset").exists() && cwd.join("scripts").exists() {
            return cwd;
        }
        if let Some(parent) = cwd.parent() {
            if parent.join("dataset").exists() && parent.join("scripts").exists() {
                return parent.to_path_buf();
            }
        }
    }
    PathBuf::from(".")
}

fn read_json_file(path: &Path) -> Option<Value> {
    let text = fs::read_to_string(path).ok()?;
    serde_json::from_str(&text).ok()
}

fn file_size_mb(path: &Path) -> f64 {
    fs::metadata(path)
        .map(|m| ((m.len() as f64) / (1024.0 * 1024.0) * 100.0).round() / 100.0)
        .unwrap_or(0.0)
}

fn is_safe_filename(name: &str) -> bool {
    !name.is_empty() && !name.contains('/') && !name.contains('\\') && !name.contains("..")
}

fn count_gt_boxes(label_path: &Path) -> usize {
    fs::read_to_string(label_path)
        .map(|txt| txt.lines().filter(|l| !l.trim().is_empty()).count())
        .unwrap_or(0)
}

fn list_plot_urls(dir: &Path, url_prefix: &str) -> Vec<Value> {
    let Ok(entries) = fs::read_dir(dir) else {
        return vec![];
    };
    let mut items = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        let ext = p
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_lowercase();
        if matches!(ext.as_str(), "png" | "svg" | "jpg" | "jpeg") {
            items.push(json!({
                "name": name,
                "url": format!("{url_prefix}/{name}"),
            }));
        }
    }
    items.sort_by(|a, b| a["name"].as_str().cmp(&b["name"].as_str()));
    items
}

fn api_error(status: StatusCode, msg: impl Into<String>) -> Response {
    (status, Json(json!({ "ok": false, "error": msg.into() }))).into_response()
}

async fn index_handler(State(state): State<AppState>) -> Response {
    let html_path = state.root.join("rust-web").join("static").join("index.html");
    match fs::read_to_string(&html_path) {
        Ok(html) => Html(html).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("Failed to load index.html: {e}"),
        )
            .into_response(),
    }
}

async fn health_handler() -> Json<Value> {
    Json(json!({
        "status": "ok",
        "engine": "rust-axum",
        "version": "1.1.0",
        "ws": true
    }))
}

async fn overview_handler(State(state): State<AppState>) -> Json<Value> {
    let dataset_stats = read_json_file(&state.root.join("artifacts").join("dataset_stats.json"));
    let experiments = read_json_file(&state.root.join("artifacts").join("experiments.json"));
    let onnx_imgsz = experiments
        .as_ref()
        .and_then(|e| e.get("export"))
        .and_then(|x| x.get("onnx_imgsz"))
        .and_then(|v| v.as_i64())
        .unwrap_or(640);

    let mut models = Vec::new();
    let best_pt = state.root.join("models").join("best.pt");
    if best_pt.exists() {
        models.push(json!({
            "key": "best_pt",
            "label": "Fine-tuned Best Model (models/best.pt)",
            "format": "PyTorch (.pt)",
            "is_onnx": false,
            "size_mb": file_size_mb(&best_pt),
            "url": "/models/best.pt",
        }));
    }
    let best_fast = state.root.join("models").join("best_fast.pt");
    if best_fast.exists() {
        models.push(json!({
            "key": "best_fast",
            "label": "Fast Live YOLO26n (models/best_fast.pt • 40+ FPS)",
            "format": "PyTorch (.pt)",
            "is_onnx": false,
            "size_mb": file_size_mb(&best_fast),
            "url": "/models/best_fast.pt",
        }));
    }
    let best_onnx = state.root.join("models").join("best.onnx");
    if best_onnx.exists() {
        models.push(json!({
            "key": "best_onnx",
            "label": format!("Exported ONNX (models/best.onnx • {}px)", onnx_imgsz),
            "format": "ONNX (.onnx)",
            "is_onnx": true,
            "imgsz": onnx_imgsz,
            "size_mb": file_size_mb(&best_onnx),
            "url": "/models/best.onnx",
        }));
    }
    if state.root.join("yolo26s.pt").exists() {
        models.push(json!({
            "key": "yolo26s_coco",
            "label": "Pretrained YOLO26s (COCO person • High-Recall)",
            "format": "PyTorch (.pt)",
            "is_onnx": false,
            "size_mb": file_size_mb(&state.root.join("yolo26s.pt")),
        }));
    }
    if state.root.join("yolo26n.pt").exists() {
        models.push(json!({
            "key": "yolo26n_coco",
            "label": "Pretrained YOLO26n (COCO person • Fast)",
            "format": "PyTorch (.pt)",
            "is_onnx": false,
            "size_mb": file_size_mb(&state.root.join("yolo26n.pt")),
        }));
    }

    let mut project_videos = Vec::new();
    let video_dir = state.root.join("video");
    if let Ok(entries) = fs::read_dir(&video_dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if !p.is_file() {
                continue;
            }
            let ext = p
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_lowercase();
            if matches!(ext.as_str(), "mp4" | "avi" | "mov" | "mkv" | "webm") {
                if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
                    project_videos.push(json!({
                        "name": name,
                        "url": format!("/videos/{name}"),
                        "size_mb": file_size_mb(&p),
                    }));
                }
            }
        }
    }
    project_videos.sort_by(|a, b| a["name"].as_str().cmp(&b["name"].as_str()));

    let best_run_plots = list_plot_urls(
        &state.root.join("artifacts").join("best_run"),
        "/artifacts/best_run",
    );
    let best_test_plots = list_plot_urls(
        &state.root.join("artifacts").join("best_test_val"),
        "/artifacts/best_test_val",
    );
    let results_csv_path = state.root.join("artifacts").join("best_run").join("results.csv");
    let results_csv_url = if results_csv_path.exists() {
        Some("/artifacts/best_run/results.csv")
    } else {
        None
    };

    Json(json!({
        "engine": "rust-axum",
        "dataset_stats": dataset_stats,
        "experiments": experiments,
        "onnx_imgsz": onnx_imgsz,
        "models": models,
        "project_videos": project_videos,
        "best_run_plots": best_run_plots,
        "best_test_plots": best_test_plots,
        "results_csv_url": results_csv_url,
    }))
}

async fn test_images_handler(State(state): State<AppState>) -> Json<Value> {
    let dir = state.root.join("dataset").join("People-1").join("test").join("images");
    let mut names = Vec::new();
    if let Ok(entries) = fs::read_dir(&dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file() {
                if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
                    names.push(name.to_string());
                }
            }
        }
    }
    names.sort();
    Json(json!({ "images": names }))
}

#[derive(Deserialize)]
struct GalleryQuery {
    split: Option<String>,
    limit: Option<usize>,
}

async fn gallery_handler(
    State(state): State<AppState>,
    Query(q): Query<GalleryQuery>,
) -> Response {
    let split = q.split.unwrap_or_else(|| "train".to_string());
    if !matches!(split.as_str(), "train" | "valid" | "test") {
        return api_error(StatusCode::BAD_REQUEST, "Invalid split");
    }
    let limit = q.limit.unwrap_or(9).clamp(1, 30);
    let img_dir = state.root.join("dataset").join("People-1").join(&split).join("images");
    let lbl_dir = state.root.join("dataset").join("People-1").join(&split).join("labels");

    let mut items = Vec::new();
    if let Ok(entries) = fs::read_dir(&img_dir) {
        let mut files: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_file())
            .collect();
        files.sort();
        for p in files.into_iter().take(limit) {
            if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
                let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("");
                let gt_count = count_gt_boxes(&lbl_dir.join(format!("{stem}.txt")));
                items.push(json!({
                    "name": name,
                    "url": format!("/dataset/{split}/images/{name}"),
                    "gt_count": gt_count,
                }));
            }
        }
    }
    Json(json!({ "split": split, "items": items })).into_response()
}

async fn predict_image_handler(
    State(state): State<AppState>,
    mut multipart: Multipart,
) -> Response {
    let mut image_bytes: Option<Vec<u8>> = None;
    let mut model_key = "best_pt".to_string();
    let mut conf = 0.25_f64;
    let mut iou = 0.45_f64;
    let mut imgsz = 640_i64;
    let mut tiled = false;
    let mut crowd_alert = 5_i64;
    let mut box_thickness = 2_i64;
    let mut show_labels = true;
    let mut show_conf = true;
    let mut return_image = true;

    while let Ok(Some(field)) = multipart.next_field().await {
        let name = field.name().unwrap_or("").to_string();
        if name == "file" {
            match field.bytes().await {
                Ok(b) => image_bytes = Some(b.to_vec()),
                Err(e) => return api_error(StatusCode::BAD_REQUEST, format!("Upload read error: {e}")),
            }
        } else if let Ok(val) = field.text().await {
            match name.as_str() {
                "model" => model_key = val,
                "conf" => conf = val.parse().unwrap_or(0.25),
                "iou" => iou = val.parse().unwrap_or(0.45),
                "imgsz" => imgsz = val.parse().unwrap_or(640),
                "tiled" => tiled = val == "true" || val == "1",
                "crowd_alert" => crowd_alert = val.parse().unwrap_or(5),
                "box_thickness" => box_thickness = val.parse().unwrap_or(2),
                "show_labels" => show_labels = val == "true" || val == "1",
                "show_conf" => show_conf = val == "true" || val == "1",
                "return_image" => return_image = val != "false" && val != "0",
                _ => {}
            }
        }
    }

    let Some(bytes) = image_bytes else {
        return api_error(StatusCode::BAD_REQUEST, "Missing image file field 'file'");
    };

    let req = json!({
        "op": "predict_image",
        "image_b64": B64.encode(bytes),
        "model_key": model_key,
        "conf": conf,
        "iou": iou,
        "imgsz": imgsz,
        "tiled": tiled,
        "crowd_alert": crowd_alert,
        "box_thickness": box_thickness,
        "show_labels": show_labels,
        "show_conf": show_conf,
        "return_image": return_image,
    });

    match state.call_worker(req).await {
        Ok(v) => Json(v).into_response(),
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

async fn ws_webcam_handler(
    ws: WebSocketUpgrade,
    State(state): State<AppState>,
) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_webcam_socket(socket, state))
}

async fn handle_webcam_socket(mut socket: WebSocket, state: AppState) {
    while let Some(Ok(msg)) = socket.recv().await {
        match msg {
            Message::Text(txt) => {
                let Ok(payload) = serde_json::from_str::<Value>(&txt) else {
                    let _ = socket
                        .send(Message::Text(
                            json!({"ok": false, "error": "invalid json"}).to_string().into(),
                        ))
                        .await;
                    continue;
                };
                let Some(image_b64) = payload.get("image_b64").and_then(|v| v.as_str()) else {
                    let _ = socket
                        .send(Message::Text(
                            json!({"ok": false, "error": "missing image_b64"}).to_string().into(),
                        ))
                        .await;
                    continue;
                };
                let req = json!({
                    "op": "predict_image",
                    "image_b64": image_b64,
                    "model_key": payload.get("model").and_then(|v| v.as_str()).unwrap_or("best_fast"),
                    "conf": payload.get("conf").and_then(|v| v.as_f64()).unwrap_or(0.25),
                    "iou": payload.get("iou").and_then(|v| v.as_f64()).unwrap_or(0.45),
                    "imgsz": payload.get("imgsz").and_then(|v| v.as_i64()).unwrap_or(320),
                    "tiled": false,
                    "crowd_alert": payload.get("crowd_alert").and_then(|v| v.as_i64()).unwrap_or(5),
                    "return_image": false,
                });
                let resp = match state.call_worker(req).await {
                    Ok(v) => v,
                    Err(e) => json!({ "ok": false, "error": e }),
                };
                if socket
                    .send(Message::Text(resp.to_string().into()))
                    .await
                    .is_err()
                {
                    break;
                }
            }
            Message::Close(_) => break,
            _ => {}
        }
    }
}

#[derive(Deserialize, Serialize)]
struct TestPredictReq {
    filename: String,
    model: Option<String>,
    conf: Option<f64>,
    iou: Option<f64>,
    imgsz: Option<i64>,
    tiled: Option<bool>,
    box_thickness: Option<i64>,
    show_labels: Option<bool>,
    show_conf: Option<bool>,
}

async fn predict_test_handler(
    State(state): State<AppState>,
    Json(body): Json<TestPredictReq>,
) -> Response {
    if !is_safe_filename(&body.filename) {
        return api_error(StatusCode::BAD_REQUEST, "Invalid test filename");
    }
    let req = json!({
        "op": "compare_test",
        "filename": body.filename,
        "model_key": body.model.unwrap_or_else(|| "best_pt".to_string()),
        "conf": body.conf.unwrap_or(0.25),
        "iou": body.iou.unwrap_or(0.45),
        "imgsz": body.imgsz.unwrap_or(640),
        "tiled": body.tiled.unwrap_or(false),
        "box_thickness": body.box_thickness.unwrap_or(2),
        "show_labels": body.show_labels.unwrap_or(true),
        "show_conf": body.show_conf.unwrap_or(true),
    });
    match state.call_worker(req).await {
        Ok(v) => Json(v).into_response(),
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

async fn video_process_handler(
    State(state): State<AppState>,
    mut multipart: Multipart,
) -> Response {
    let out_dir = state.root.join("artifacts").join("video_outputs");
    let _ = fs::create_dir_all(&out_dir);
    let tmp_dir = env::temp_dir().join("people_det_rust_videos");
    let _ = fs::create_dir_all(&tmp_dir);

    let mut uploaded_path: Option<PathBuf> = None;
    let mut source_name = String::new();
    let mut project_video: Option<String> = None;
    let mut model_key = "best_pt".to_string();
    let mut conf = 0.25_f64;
    let mut iou = 0.45_f64;
    let mut imgsz = 640_i64;
    let mut stride = 3_i64;
    let mut tiled = false;
    let mut crowd_alert = 5_i64;
    let mut box_thickness = 2_i64;
    let mut show_labels = true;
    let mut show_conf = true;

    while let Ok(Some(field)) = multipart.next_field().await {
        let name = field.name().unwrap_or("").to_string();
        if name == "file" {
            let fname = field.file_name().unwrap_or("upload.mp4").to_string();
            let ext = Path::new(&fname)
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("mp4");
            let data = match field.bytes().await {
                Ok(b) => b,
                Err(e) => return api_error(StatusCode::BAD_REQUEST, format!("Video read error: {e}")),
            };
            if !data.is_empty() {
                let p = tmp_dir.join(format!("{}.{}", Uuid::new_v4(), ext));
                if let Err(e) = fs::write(&p, &data) {
                    return api_error(StatusCode::INTERNAL_SERVER_ERROR, format!("Write error: {e}"));
                }
                source_name = fname;
                uploaded_path = Some(p);
            }
        } else if let Ok(val) = field.text().await {
            match name.as_str() {
                "project_video" => {
                    if !val.trim().is_empty() {
                        project_video = Some(val.trim().to_string());
                    }
                }
                "model" => model_key = val,
                "conf" => conf = val.parse().unwrap_or(0.25),
                "iou" => iou = val.parse().unwrap_or(0.45),
                "imgsz" => imgsz = val.parse().unwrap_or(640),
                "stride" => stride = val.parse().unwrap_or(3),
                "tiled" => tiled = val == "true" || val == "1",
                "crowd_alert" => crowd_alert = val.parse().unwrap_or(5),
                "box_thickness" => box_thickness = val.parse().unwrap_or(2),
                "show_labels" => show_labels = val == "true" || val == "1",
                "show_conf" => show_conf = val == "true" || val == "1",
                _ => {}
            }
        }
    }

    let input_path = if let Some(p) = uploaded_path {
        p
    } else if let Some(pv) = project_video {
        if !is_safe_filename(&pv) {
            return api_error(StatusCode::BAD_REQUEST, "Invalid project video name");
        }
        let p = state.root.join("video").join(&pv);
        if !p.exists() {
            return api_error(StatusCode::NOT_FOUND, format!("Video not found: {pv}"));
        }
        source_name = pv;
        p
    } else {
        return api_error(StatusCode::BAD_REQUEST, "Provide either 'file' or 'project_video'");
    };

    let job_id = Uuid::new_v4().to_string();
    let out_mp4 = out_dir.join(format!("{job_id}.mp4"));
    let out_csv = out_dir.join(format!("{job_id}.csv"));
    let status_json = out_dir.join(format!("{job_id}.json"));
    let video_url = format!("/artifacts/video_outputs/{job_id}.mp4");
    let csv_url = format!("/artifacts/video_outputs/{job_id}.csv");

    let initial = json!({
        "state": "running",
        "pct": 0.01,
        "message": "Starting video detection job...",
        "source_name": source_name,
    });
    let _ = fs::write(&status_json, initial.to_string());

    let script = state.root.join("scripts").join("process_video_job.py");
    let mut cmd = Command::new("python");
    cmd.arg("-u")
        .arg(script)
        .arg("--input")
        .arg(&input_path)
        .arg("--output")
        .arg(&out_mp4)
        .arg("--csv-output")
        .arg(&out_csv)
        .arg("--status-json")
        .arg(&status_json)
        .arg("--video-url")
        .arg(&video_url)
        .arg("--csv-url")
        .arg(&csv_url)
        .arg("--model")
        .arg(&model_key)
        .arg("--conf")
        .arg(conf.to_string())
        .arg("--iou")
        .arg(iou.to_string())
        .arg("--imgsz")
        .arg(imgsz.to_string())
        .arg("--stride")
        .arg(stride.to_string())
        .arg("--crowd-alert")
        .arg(crowd_alert.to_string())
        .arg("--box-thickness")
        .arg(box_thickness.to_string())
        .arg("--show-labels")
        .arg(if show_labels { "1" } else { "0" })
        .arg("--show-conf")
        .arg(if show_conf { "1" } else { "0" })
        .arg("--source-name")
        .arg(&source_name)
        .current_dir(&state.root)
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit());
    if tiled {
        cmd.arg("--tiled");
    }

    match cmd.spawn() {
        Ok(mut child) => {
            tokio::spawn(async move {
                let _ = child.wait().await;
            });
            Json(json!({ "ok": true, "job_id": job_id })).into_response()
        }
        Err(e) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("Failed to launch video job: {e}"),
        ),
    }
}

async fn video_job_status_handler(
    State(state): State<AppState>,
    AxumPath(job_id): AxumPath<String>,
) -> Response {
    if !is_safe_filename(&job_id) {
        return api_error(StatusCode::BAD_REQUEST, "Invalid job_id");
    }
    let status_json = state
        .root
        .join("artifacts")
        .join("video_outputs")
        .join(format!("{job_id}.json"));
    for attempt in 0..4 {
        if let Some(v) = read_json_file(&status_json) {
            return (
                StatusCode::OK,
                [(header::CACHE_CONTROL, "no-store")],
                Json(v),
            )
                .into_response();
        }
        if attempt < 3 {
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
    }
    api_error(StatusCode::NOT_FOUND, "Job not found")
}

async fn benchmark_handler(State(state): State<AppState>) -> Response {
    match state.call_worker(json!({ "op": "benchmark" })).await {
        Ok(v) => Json(v).into_response(),
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

#[tokio::main]
async fn main() {
    let root = resolve_app_root();
    println!("[rust-web] workspace root: {}", root.display());

    let worker_tx = spawn_worker_actor(root.clone());
    let state = AppState {
        root: root.clone(),
        worker_tx,
    };

    let app = Router::new()
        .route("/", get(index_handler))
        .route("/api/health", get(health_handler))
        .route("/api/overview", get(overview_handler))
        .route("/api/test-images", get(test_images_handler))
        .route("/api/gallery", get(gallery_handler))
        .route("/api/predict/image", post(predict_image_handler))
        .route("/api/predict/test", post(predict_test_handler))
        .route("/api/video/process", post(video_process_handler))
        .route("/api/video/job/{id}", get(video_job_status_handler))
        .route("/api/benchmark", post(benchmark_handler))
        .route("/ws/webcam", get(ws_webcam_handler))
        .nest_service("/static", ServeDir::new(root.join("rust-web").join("static")))
        .nest_service("/videos", ServeDir::new(root.join("video")))
        .nest_service("/artifacts", ServeDir::new(root.join("artifacts")))
        .nest_service("/dataset", ServeDir::new(root.join("dataset").join("People-1")))
        .nest_service("/models", ServeDir::new(root.join("models")))
        .layer(DefaultBodyLimit::max(250 * 1024 * 1024))
        .layer(CorsLayer::permissive())
        .fallback_service(ServeDir::new(root.join("rust-web").join("static")))
        .with_state(state);

    let host = env::var("HOST").unwrap_or_else(|_| "127.0.0.1".to_string());
    let port: u16 = env::var("PORT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8501);
    let addr = format!("{host}:{port}");
    println!("[rust-web] listening on http://{addr}");
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .expect("Failed to bind port");
    axum::serve(listener, app).await.expect("Server error");
}
