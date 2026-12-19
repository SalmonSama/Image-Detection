# People Detection Web App — Rust (Axum) + YOLO26

End-to-end **People Object Detection** project built following **Lecture_W06_T12** and the **BOI-STEM++ / SUT Team-based Hands-on Project** workflow, served by a **Rust (`axum` + `tokio`)** web server with **High-Recall CCTV tuning** and built-in `video/` folder detection.

## Dataset Overview
- **Name:** People Dataset (v1)
- **Source:** [Roboflow Universe — capstone-ssbpj/people-fycjl/dataset/1](https://universe.roboflow.com/capstone-ssbpj/people-fycjl/dataset/1)
- **Total Images:** `471` images (`416 × 416`, `2,032` bounding box annotations)
- **Class:** `1` active class (`Person`) — originally 5 classes (1 remapped, 4 dropped)
- **Dataset Split:**
  - **Train Set:** `326` images (**69%**) — `1,430` annotations
  - **Valid Set:** `88` images (**19%**) — `347` annotations
  - **Test Set:** `57` images (**12%**) — `255` annotations
- **Preprocessing / Augmentations:** Auto-Orient Applied / No augmentations were applied

## Project Structure
```text
Image-Detection/
├── rust-web/                           # Rust Web Application (Axum + Tokio)
│   ├── Cargo.toml
│   ├── src/main.rs                     # HTTP API, static/video streaming & async job spawning
│   └── static/                         # index.html, style.css, app.js
├── video/                              # Project videos (video1.mp4, video2.mp4, video3.mp4)
├── src/
│   └── inference.py                    # Standard & High-Recall CCTV tiled inference + H.264 pipeline
├── scripts/
│   ├── prepare_dataset.py              # Extract zip, fix data.yaml, compute dataset_stats.json
│   ├── train_and_tune.py               # Initial 3 experiments (Exp 1–3)
│   ├── tune_high_recall.py             # High-Recall 640px transfer learning (Exp 4–5)
│   ├── inference_worker.py             # Persistent JSON-lines worker cached by Rust server
│   └── process_video_job.py            # Async video detection worker with live JSON progress
├── models/
│   ├── best.pt                         # Winning fine-tuned PyTorch weights
│   └── best.onnx                       # Exported simplified ONNX model
├── artifacts/                          # Stats, experiments.json, plots & processed video outputs
├── dataset/People-1/                   # Extracted Roboflow dataset
├── app.py                              # Legacy Streamlit UI (optional fallback)
├── Train_People_Detection_YOLO26.ipynb # Google Colab GPU training notebook
└── requirements.txt
```

## Quick Start (Rust Web App)

### 1. Build the Rust Server
```powershell
cd rust-web
cargo build --release
```

### 2. Run the Web App
```powershell
.\rust-web\target\release\people-detection-web.exe
```
Open **http://127.0.0.1:8501** in your browser.

## Features
- **🎬 Video Detection (`video/` Folder):** 1-click detection on `video1.mp4`, `video2.mp4`, `video3.mp4` or custom uploads, **High-Recall CCTV Tiled Mode** (2×2 overlapping tiles + NMS), live progress bar, playable H.264 MP4, timeline chart, and CSV export.
- **🎯 Image & Live Webcam:** Upload multiple images or stream your webcam in real-time, Crowd Alert banner, download PNG / CSV / JSON.
- **🧪 Test Set Explorer (57 Images):** Ground Truth vs Prediction side-by-side with per-image TP/FP/FN/Precision/Recall/F1 and batch grid preview.
- **📊 Dataset Overview (471 Images):** Exact 69% / 19% / 12% split visualization, bounding-box histogram, and split gallery.
- **🔬 Training & Tuning:** Compare all 5 experiments (`Exp 1–5`), interactive `results.csv` curves, and Lecture W06 T12 evaluation plots (`BoxF1`, `BoxP`, `BoxR`, `BoxPR`, `Confusion Matrix`, `results`, `val_batch`).
- **📦 Model Export & Workflow:** Download `best.pt` / `best.onnx` and run a live CPU latency benchmark.

## Hybrid Deployment: Vercel (Frontend) + Rust Backend

### Option A: Vercel + Cloudflare Tunnel (เร็วที่สุด เหมาะสำหรับเดโม/พรีเซนต์)
1. **Deploy Frontend บน Vercel:** Push โปรเจกต์ขึ้น GitHub แล้ว Import ใน Vercel (ไฟล์ [vercel.json](vercel.json) และ [.vercelignore](.vercelignore) ตั้งค่าให้ deploy เฉพาะ `rust-web/static/` อัตโนมัติ)
2. **เปิด Backend + HTTPS Tunnel บนเครื่องนี้:**
   ```powershell
   .\scripts\start_public_tunnel.ps1
   ```
3. คัดลอกลิงก์ `https://xxxx.trycloudflare.com` ที่แสดงขึ้นมา ไปวางในช่อง **🌐 Backend Connection** ด้านซ้ายของเว็บ Vercel แล้วกด **Connect**  
   *(หรือเปิดลิงก์แบบแชร์ได้ทันที: `https://<your-app>.vercel.app/?api=https://xxxx.trycloudflare.com`)*

### Option B: Vercel + Docker Backend (เปิด 24/7 เช่น Hugging Face Spaces)
1. สร้าง **Docker Space** บน Hugging Face Spaces แล้วอัปโหลดโปรเจกต์ (มี [Dockerfile](Dockerfile) และ [.dockerignore](.dockerignore) พร้อมพอร์ต `7860` และ `HOST=0.0.0.0` ให้แล้ว)
2. ใส่ URL ของ Space ลงใน [rust-web/static/config.js](rust-web/static/config.js) (`window.__API_BASE__ = "https://..."`) หรือกรอกผ่านช่อง **Backend Connection** บนหน้าเว็บ Vercel
