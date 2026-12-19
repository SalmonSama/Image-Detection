from __future__ import annotations

import io
import json
import random
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image
from plotly.subplots import make_subplots

from src.inference import (
    compute_image_match_stats,
    create_demo_video_from_images,
    draw_ground_truth,
    load_model,
    load_yolo_ground_truth,
    predict_image,
    process_video,
)

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "dataset" / "People-1"
MODELS_DIR = ROOT / "models"
ARTIFACTS_DIR = ROOT / "artifacts"
BEST_RUN_DIR = ARTIFACTS_DIR / "best_run"
BEST_TEST_VAL_DIR = ARTIFACTS_DIR / "best_test_val"
DATASET_STATS_PATH = ARTIFACTS_DIR / "dataset_stats.json"
EXPERIMENTS_PATH = ARTIFACTS_DIR / "experiments.json"
DEMO_VIDEO_PATH = ARTIFACTS_DIR / "demo_people_test.mp4"
ROBOFLOW_URL = "https://universe.roboflow.com/capstone-ssbpj/people-fycjl/dataset/1"

st.set_page_config(
    page_title="People Detection Web App — YOLO26",
    page_icon="👥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom Styling (SUT / BOI-STEM++ inspired orange -> deep violet palette)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .main .block-container {
        padding-top: 1.25rem;
        padding-bottom: 2.5rem;
        max-width: 1380px;
    }
    .hero-banner {
        background: linear-gradient(120deg, #EA580C 0%, #C2410C 42%, #6D28D9 100%);
        color: #FFFFFF;
        padding: 1.5rem 1.85rem;
        border-radius: 16px;
        margin-bottom: 1.15rem;
        box-shadow: 0 10px 28px rgba(109, 40, 217, 0.16);
    }
    .hero-banner h1 {
        color: #FFFFFF !important;
        margin: 0 0 0.35rem 0;
        font-size: 1.95rem;
        font-weight: 800;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        color: rgba(255, 255, 255, 0.92);
        font-size: 0.98rem;
        margin: 0 0 0.7rem 0;
    }
    .hero-pills {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
    }
    .hero-pill {
        background: rgba(255, 255, 255, 0.18);
        border: 1px solid rgba(255, 255, 255, 0.28);
        color: #FFFFFF;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .hero-pill a {
        color: #FFFFFF !important;
        text-decoration: underline;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-top: 4px solid #EA580C;
        border-radius: 12px;
        padding: 0.9rem 1.05rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        margin-bottom: 0.5rem;
    }
    .kpi-card.purple { border-top-color: #7C3AED; }
    .kpi-card.emerald { border-top-color: #10B981; }
    .kpi-card.sky { border-top-color: #0284C7; }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        color: #6B7280;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 800;
        color: #111827;
        margin-top: 0.15rem;
        line-height: 1.15;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #6B7280;
        margin-top: 0.2rem;
    }
    .split-bar {
        display: flex;
        width: 100%;
        height: 28px;
        border-radius: 999px;
        overflow: hidden;
        font-size: 0.8rem;
        font-weight: 700;
        color: #FFFFFF;
        margin: 0.4rem 0 0.85rem 0;
        box-shadow: inset 0 1px 2px rgba(0, 0, 0, 0.12);
    }
    .split-train { background: #D97706; display: flex; align-items: center; justify-content: center; }
    .split-valid { background: #0284C7; display: flex; align-items: center; justify-content: center; }
    .split-test  { background: #7C3AED; display: flex; align-items: center; justify-content: center; }
    .section-note {
        background: #FFF7ED;
        border-left: 4px solid #EA580C;
        padding: 0.7rem 0.95rem;
        border-radius: 8px;
        font-size: 0.88rem;
        color: #431407;
        margin-bottom: 0.9rem;
    }
    .workflow-step {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        height: 100%;
        margin-bottom: 0.5rem;
    }
    .workflow-step b {
        color: #EA580C;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached Data & Model Loaders
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_json_file(path_str: str) -> dict | None:
    p = Path(path_str)
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource(show_spinner="กำลังโหลดโมเดล YOLO26...")
def get_cached_model(model_path_str: str, mtime: float):
    # mtime in signature ensures cache invalidates if weights file is updated
    _ = mtime
    return load_model(model_path_str)


def list_split_images(split: str) -> list[Path]:
    img_dir = DATASET_DIR / split / "images"
    if not img_dir.exists():
        return []
    return sorted(
        p for p in img_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    )


def pil_to_png_bytes(img_rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img_rgb).save(buf, format="PNG")
    return buf.getvalue()


def kpi_card(label: str, value: str, sub: str = "", accent: str = "") -> str:
    cls = f"kpi-card {accent}".strip()
    return (
        f'<div class="{cls}">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-sub">{sub}</div>'
        f"</div>"
    )


def safe_load_active_model(model_path: str):
    p = Path(model_path)
    mtime = p.stat().st_mtime if p.exists() else 0.0
    return get_cached_model(model_path, mtime)


# ---------------------------------------------------------------------------
# Load Metadata
# ---------------------------------------------------------------------------
dataset_stats = load_json_file(str(DATASET_STATS_PATH))
experiments_data = load_json_file(str(EXPERIMENTS_PATH))

best_pt_path = MODELS_DIR / "best.pt"
best_onnx_path = MODELS_DIR / "best.onnx"
onnx_imgsz = (
    int(experiments_data.get("export", {}).get("onnx_imgsz", 416))
    if experiments_data
    else 416
)

# ---------------------------------------------------------------------------
# Header Banner
# ---------------------------------------------------------------------------
total_imgs = dataset_stats["total_images"] if dataset_stats else 471
train_pct = dataset_stats["splits"]["train"]["percent"] if dataset_stats else 69
valid_pct = dataset_stats["splits"]["valid"]["percent"] if dataset_stats else 19
test_pct = dataset_stats["splits"]["test"]["percent"] if dataset_stats else 12

st.markdown(
    f"""
    <div class="hero-banner">
      <h1>👥 People Detection Web App — YOLO26 (Lecture W06 T12)</h1>
      <p class="hero-subtitle">
        BOI-STEM++ / SUT Team-based Hands-on Project • ตรวจจับบุคคลแบบ Real-time พร้อม Dataset Analytics,
        Hyperparameter Tuning และ Export โมเดล <code>.pt</code> / <code>.onnx</code>
      </p>
      <div class="hero-pills">
        <span class="hero-pill">📊 People Dataset: {total_imgs} Images</span>
        <span class="hero-pill">Train {train_pct}% • Valid {valid_pct}% • Test {test_pct}%</span>
        <span class="hero-pill">Class: Person (nc=1)</span>
        <span class="hero-pill">🔗 <a href="{ROBOFLOW_URL}" target="_blank">Roboflow Universe v1</a></span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
st.sidebar.header("⚙️ การตั้งค่าโมเดล (Controls)")

model_options: list[tuple[str, str, bool, bool]] = []
# tuple: (display_label, path_or_name, is_onnx, filter_person_only)
if best_pt_path.exists():
    model_options.append(("Fine-tuned YOLO26n (models/best.pt)", str(best_pt_path), False, False))
if best_onnx_path.exists():
    model_options.append(("Exported ONNX (models/best.onnx)", str(best_onnx_path), True, False))
model_options.append(("Pretrained YOLO26n (COCO person)", "yolo26n.pt", False, True))

selected_label = st.sidebar.selectbox(
    "เลือกโมเดลสำหรับทำนาย",
    options=[m[0] for m in model_options],
    index=0,
)
selected_opt = next(m for m in model_options if m[0] == selected_label)
active_model_path = selected_opt[1]
is_onnx_model = selected_opt[2]
filter_person_only = selected_opt[3]

custom_weight_file = st.sidebar.file_uploader(
    "หรืออัปโหลดไฟล์โมเดล (.pt / .onnx)",
    type=["pt", "onnx"],
    help="อัปโหลดน้ำหนักโมเดลที่เทรนเองจาก Google Colab เพื่อใช้งานทันที",
)
if custom_weight_file is not None:
    tmp_dir = Path(tempfile.gettempdir()) / "people_detection_uploads"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    custom_path = tmp_dir / custom_weight_file.name
    custom_path.write_bytes(custom_weight_file.getvalue())
    active_model_path = str(custom_path)
    is_onnx_model = custom_path.suffix.lower() == ".onnx"
    filter_person_only = False
    st.sidebar.success(f"ใช้โมเดลอัปโหลด: {custom_weight_file.name}")

conf_thresh = st.sidebar.slider("Confidence Threshold", 0.05, 0.95, 0.25, 0.05)
iou_thresh = st.sidebar.slider("IoU Threshold (NMS)", 0.10, 0.95, 0.45, 0.05)

if is_onnx_model and custom_weight_file is None:
    imgsz = onnx_imgsz
    st.sidebar.selectbox(
        "Inference Image Size (imgsz)",
        options=[onnx_imgsz],
        index=0,
        disabled=True,
    )
    st.sidebar.caption(f"ℹ️ ONNX ถูกล็อกขนาดอินพุตไว้ที่ **{onnx_imgsz}×{onnx_imgsz}** ตามตอน Export")
else:
    default_imgsz = int(experiments_data.get("winner_imgsz", 416)) if experiments_data else 416
    imgsz_choices = [416, 512, 640]
    default_idx = imgsz_choices.index(default_imgsz) if default_imgsz in imgsz_choices else 0
    imgsz = st.sidebar.selectbox("Inference Image Size (imgsz)", options=imgsz_choices, index=default_idx)

st.sidebar.divider()
st.sidebar.subheader("🎨 การแสดงผล & แจ้งเตือน")
crowd_alert_n = st.sidebar.slider("แจ้งเตือนเมื่อพบคน ≥ (Crowd Alert)", 1, 20, 5, 1)
box_thickness = st.sidebar.slider("ความหนาเส้นกรอบ (px)", 1, 6, 2, 1)
show_labels = st.sidebar.checkbox("แสดงชื่อคลาส & ID", value=True)
show_conf = st.sidebar.checkbox("แสดงค่าความมั่นใจ (%)", value=True)

if experiments_data:
    st.sidebar.divider()
    st.sidebar.caption(
        f"🏆 **Best Model:** `{experiments_data['winner_name']}`  \n"
        f"Val mAP@0.5: **{experiments_data['winner_val']['map50']:.3f}** | "
        f"Test mAP@0.5: **{experiments_data['winner_test']['map50']:.3f}**"
    )

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_infer, tab_video, tab_test, tab_dataset, tab_train, tab_export = st.tabs(
    [
        "🎯 Image & Camera Inference",
        "🎬 Video Detection",
        "🧪 Test Set Explorer (57)",
        "📊 Dataset Overview (471)",
        "🔬 Training & Tuning",
        "📦 Model Export & Workflow",
    ]
)

# ===========================================================================
# TAB 1: IMAGE & CAMERA INFERENCE
# ===========================================================================
with tab_infer:
    st.markdown(
        '<div class="section-note">อัปโหลดรูปภาพ (เดี่ยวหรือหลายภาพพร้อมกัน) หรือถ่ายภาพจากกล้องเว็บแคมเพื่อตรวจจับบุคคลแบบ Real-time</div>',
        unsafe_allow_html=True,
    )
    mode = st.radio(
        "โหมดนำเข้าภาพ",
        options=["📁 อัปโหลดรูปภาพ (Upload Images)", "📷 กล้องสด (Camera Snapshot)"],
        horizontal=True,
    )

    input_items: list[tuple[str, np.ndarray]] = []
    if mode.startswith("📁"):
        uploads = st.file_uploader(
            "เลือกรูปภาพ (.jpg, .jpeg, .png, .webp)",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
        )
        if uploads:
            for up in uploads:
                img_rgb = np.array(Image.open(up).convert("RGB"))
                input_items.append((up.name, img_rgb))
    else:
        cam = st.camera_input("ถ่ายภาพจากกล้องเพื่อทดสอบโมเดล")
        if cam is not None:
            img_rgb = np.array(Image.open(cam).convert("RGB"))
            input_items.append(("camera_snapshot.png", img_rgb))

    if not input_items:
        st.info("⬆️ อัปโหลดรูปภาพด้านบน หรือสลับไปที่แท็บ **Test Set Explorer (57)** เพื่อลองกดทดสอบกับชุดข้อมูลจริงได้ทันที")
    else:
        model = safe_load_active_model(active_model_path)
        for idx, (fname, img_rgb) in enumerate(input_items):
            if idx > 0:
                st.divider()
            annotated_rgb, dets, infer_ms = predict_image(
                model=model,
                image_rgb=img_rgb,
                conf=conf_thresh,
                iou=iou_thresh,
                imgsz=imgsz,
                filter_person_only=filter_person_only,
                box_thickness=box_thickness,
                show_labels=show_labels,
                show_conf=show_conf,
            )
            people_count = len(dets)
            avg_conf = float(np.mean([d["confidence"] for d in dets])) if dets else 0.0
            is_alert = people_count >= crowd_alert_n

            if is_alert:
                st.warning(f"⚠️ **Crowd Alert:** พบบุคคลจำนวน **{people_count} คน** ในภาพ `{fname}` (เกณฑ์แจ้งเตือน ≥ {crowd_alert_n})")

            c1, c2, c3, c4 = st.columns(4)
            c1.markdown(kpi_card("People Count", f"{people_count}", fname, "purple"), unsafe_allow_html=True)
            c2.markdown(kpi_card("Avg Confidence", f"{avg_conf * 100:.1f}%", f"Threshold ≥ {conf_thresh:.2f}", "emerald"), unsafe_allow_html=True)
            c3.markdown(kpi_card("Inference Time", f"{infer_ms:.1f} ms", f"imgsz={imgsz}", "sky"), unsafe_allow_html=True)
            c4.markdown(
                kpi_card("Crowd Status", "ALERT" if is_alert else "Normal", f"Limit: {crowd_alert_n} คน", "" if is_alert else "emerald"),
                unsafe_allow_html=True,
            )

            col_orig, col_pred = st.columns(2)
            with col_orig:
                st.markdown("**Original Image**")
                st.image(img_rgb, width="stretch")
            with col_pred:
                st.markdown("**Detected Output**")
                st.image(annotated_rgb, width="stretch")

            if dets:
                det_df = pd.DataFrame(
                    [
                        {
                            "ID": d["id"],
                            "Class": d["class_name"],
                            "Confidence (%)": round(d["confidence"] * 100, 1),
                            "BBox (x1, y1, x2, y2)": str(d["bbox"]),
                            "Size (W×H px)": f"{d['width_px']:.0f}×{d['height_px']:.0f}",
                            "Area (%)": d["area_pct"],
                        }
                        for d in dets
                    ]
                )
                st.dataframe(det_df, width="stretch", hide_index=True)

                dl1, dl2, dl3 = st.columns(3)
                with dl1:
                    st.download_button(
                        "⬇️ Download Annotated PNG",
                        data=pil_to_png_bytes(annotated_rgb),
                        file_name=f"detected_{Path(fname).stem}.png",
                        mime="image/png",
                        key=f"dl_png_{idx}_{fname}",
                        width="stretch",
                    )
                with dl2:
                    st.download_button(
                        "⬇️ Download Detections CSV",
                        data=det_df.to_csv(index=False).encode("utf-8-sig"),
                        file_name=f"detections_{Path(fname).stem}.csv",
                        mime="text/csv",
                        key=f"dl_csv_{idx}_{fname}",
                        width="stretch",
                    )
                with dl3:
                    st.download_button(
                        "⬇️ Download Detections JSON",
                        data=json.dumps({"image": fname, "count": people_count, "detections": dets}, indent=2, ensure_ascii=False).encode("utf-8"),
                        file_name=f"detections_{Path(fname).stem}.json",
                        mime="application/json",
                        key=f"dl_json_{idx}_{fname}",
                        width="stretch",
                    )
            else:
                st.info("ไม่พบบุคคลที่ค่า Confidence นี้ — ลองลด Confidence Threshold ที่แถบด้านซ้าย")

# ===========================================================================
# TAB 2: VIDEO DETECTION
# ===========================================================================
with tab_video:
    st.markdown(
        '<div class="section-note">อัปโหลดวิดีโอ (<code>.mp4</code>, <code>.avi</code>, <code>.mov</code>) หรือสร้าง Demo Video จาก Test Set เพื่อทดสอบการตรวจจับและนับจำนวนคนตามเวลา (แปลงเป็น H.264 MP4 อัตโนมัติ)</div>',
        unsafe_allow_html=True,
    )

    vcol1, vcol2 = st.columns([2, 1])
    with vcol1:
        vid_upload = st.file_uploader("อัปโหลดไฟล์วิดีโอ", type=["mp4", "avi", "mov", "mkv"])
    with vcol2:
        stride_label = st.selectbox(
            "Frame Stride (เร่งความเร็วบน CPU)",
            options=["Every frame (1)", "Every 2nd frame (2)", "Every 3rd frame (3)"],
            index=1,
        )
        frame_stride = int(stride_label.split("(")[1].rstrip(")"))

    btn_demo = st.button("🎞️ Generate Demo Video from Test Set (1-Click)", width="stretch")

    video_source_path: Path | None = None
    if btn_demo:
        test_imgs = list_split_images("test")
        if len(test_imgs) >= 1:
            with st.spinner("กำลังสร้าง Demo Video จากภาพ Test Set..."):
                sample_imgs = test_imgs[:10]
                create_demo_video_from_images(sample_imgs, DEMO_VIDEO_PATH, fps=2.0, frames_per_image=3)
            st.session_state["active_video_path"] = str(DEMO_VIDEO_PATH)
            st.session_state["active_video_name"] = "demo_people_test.mp4"
            st.success(f"สร้าง Demo Video จาก {len(sample_imgs)} ภาพเรียบร้อย!")
        else:
            st.error("ไม่พบภาพใน Test Set")

    if vid_upload is not None:
        tmp_vid_dir = Path(tempfile.gettempdir()) / "people_detection_videos"
        tmp_vid_dir.mkdir(parents=True, exist_ok=True)
        in_path = tmp_vid_dir / vid_upload.name
        in_path.write_bytes(vid_upload.getvalue())
        st.session_state["active_video_path"] = str(in_path)
        st.session_state["active_video_name"] = vid_upload.name

    saved_vpath = st.session_state.get("active_video_path")
    if saved_vpath and Path(saved_vpath).exists():
        video_source_path = Path(saved_vpath)
        st.caption(f"วิดีโอที่พร้อมทดสอบ: `{st.session_state.get('active_video_name', video_source_path.name)}`")

        if st.button("🚀 Run Video Detection", type="primary"):
            out_dir = Path(tempfile.gettempdir()) / "people_detection_videos"
            out_dir.mkdir(parents=True, exist_ok=True)
            out_mp4 = out_dir / f"annotated_{video_source_path.stem}_{int(time.time())}.mp4"
            prog = st.progress(0.0, text="เริ่มต้นประมวลผลวิดีโอ...")
            model = safe_load_active_model(active_model_path)
            summary = process_video(
                model=model,
                input_video_path=video_source_path,
                output_mp4_path=out_mp4,
                conf=conf_thresh,
                iou=iou_thresh,
                imgsz=imgsz,
                frame_stride=frame_stride,
                filter_person_only=filter_person_only,
                box_thickness=box_thickness,
                show_labels=show_labels,
                show_conf=show_conf,
                progress_cb=lambda pct, msg: prog.progress(pct, text=msg),
            )
            st.session_state["video_result"] = summary
            st.success("ประมวลผลวิดีโอเสร็จสมบูรณ์!")

    vid_res = st.session_state.get("video_result")
    if vid_res and Path(vid_res["output_path"]).exists():
        m1, m2, m3, m4 = st.columns(4)
        m1.markdown(kpi_card("Peak People", str(vid_res["peak_people"]), "สูงสุดใน 1 เฟรม", ""), unsafe_allow_html=True)
        m2.markdown(kpi_card("Avg People", f"{round(vid_res['avg_people'])}", f"ทั้งหมด {vid_res['total_frames']} เฟรม", "purple"), unsafe_allow_html=True)
        m3.markdown(kpi_card("Avg Latency", f"{vid_res['avg_latency_ms']:.1f} ms", f"ประมวลผล {vid_res['processed_frames']} เฟรม", "sky"), unsafe_allow_html=True)
        m4.markdown(kpi_card("Effective FPS", f"{vid_res['effective_fps']:.1f}", f"Stride={vid_res['frame_stride']}", "emerald"), unsafe_allow_html=True)

        vc1, vc2 = st.columns([1.2, 1])
        with vc1:
            st.markdown("**Annotated Output Video (H.264 MP4)**")
            st.video(Path(vid_res["output_path"]).read_bytes(), format="video/mp4")
        with vc2:
            st.markdown("**People Count Timeline**")
            fc_df = pd.DataFrame(vid_res["frame_counts"])
            fig_t = px.area(
                fc_df,
                x="time_sec",
                y="count",
                labels={"time_sec": "Time (sec)", "count": "Detected People"},
                color_discrete_sequence=["#EA580C"],
            )
            fig_t.add_hline(y=crowd_alert_n, line_dash="dash", line_color="#7C3AED", annotation_text=f"Alert ({crowd_alert_n})")
            fig_t.update_layout(height=340, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig_t, width="stretch")

        fc_df = pd.DataFrame(vid_res["frame_counts"])
        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "⬇️ Download Annotated Video (.mp4)",
                data=Path(vid_res["output_path"]).read_bytes(),
                file_name=Path(vid_res["output_path"]).name,
                mime="video/mp4",
                width="stretch",
            )
        with d2:
            st.download_button(
                "⬇️ Download Frame Count Log (.csv)",
                data=fc_df.to_csv(index=False).encode("utf-8-sig"),
                file_name="video_frame_counts.csv",
                mime="text/csv",
                width="stretch",
            )

# ===========================================================================
# TAB 3: TEST SET EXPLORER (57 IMAGES)
# ===========================================================================
with tab_test:
    test_images = list_split_images("test")
    if not test_images:
        st.error("ไม่พบภาพ Test Set ใน `dataset/People-1/test/images` กรุณารัน `python scripts/prepare_dataset.py`")
    else:
        if "test_idx" not in st.session_state:
            st.session_state["test_idx"] = 0

        nav1, nav2, nav3, nav4 = st.columns([1, 1, 1, 3])
        with nav1:
            if st.button("⬅️ Prev", width="stretch"):
                st.session_state["test_idx"] = (st.session_state["test_idx"] - 1) % len(test_images)
        with nav2:
            if st.button("Next ➡️", width="stretch"):
                st.session_state["test_idx"] = (st.session_state["test_idx"] + 1) % len(test_images)
        with nav3:
            if st.button("🎲 Random", width="stretch"):
                st.session_state["test_idx"] = random.randint(0, len(test_images) - 1)
        with nav4:
            picked = st.selectbox(
                "เลือกภาพใน Test Set",
                options=list(range(len(test_images))),
                index=st.session_state["test_idx"],
                format_func=lambda i: f"[{i + 1}/{len(test_images)}] {test_images[i].name}",
                label_visibility="collapsed",
            )
            st.session_state["test_idx"] = picked

        cur_img_path = test_images[st.session_state["test_idx"]]
        cur_lbl_path = DATASET_DIR / "test" / "labels" / f"{cur_img_path.stem}.txt"
        img_rgb = np.array(Image.open(cur_img_path).convert("RGB"))
        h, w = img_rgb.shape[:2]

        gt_boxes = load_yolo_ground_truth(cur_lbl_path, w, h)
        gt_canvas = draw_ground_truth(img_rgb, gt_boxes, box_thickness=box_thickness, show_labels=show_labels)

        model = safe_load_active_model(active_model_path)
        pred_canvas, dets, infer_ms = predict_image(
            model=model,
            image_rgb=img_rgb,
            conf=conf_thresh,
            iou=iou_thresh,
            imgsz=imgsz,
            filter_person_only=filter_person_only,
            box_thickness=box_thickness,
            show_labels=show_labels,
            show_conf=show_conf,
        )
        pred_boxes = [d["bbox"] for d in dets]
        match = compute_image_match_stats(pred_boxes, gt_boxes, iou_thresh=0.5)

        s1, s2, s3, s4, s5, s6 = st.columns(6)
        s1.markdown(kpi_card("Ground Truth", str(len(gt_boxes)), "Roboflow", "emerald"), unsafe_allow_html=True)
        s2.markdown(kpi_card("Predicted", str(len(dets)), f"{infer_ms:.1f} ms", ""), unsafe_allow_html=True)
        s3.markdown(kpi_card("TP", str(match["tp"]), "Matched", "emerald"), unsafe_allow_html=True)
        s4.markdown(kpi_card("FP / FN", f"{match['fp']} / {match['fn']}", "Wrong / Missed", "purple"), unsafe_allow_html=True)
        s5.markdown(kpi_card("Precision", f"{match['precision']:.2f}", "IoU≥0.50", "sky"), unsafe_allow_html=True)
        s6.markdown(kpi_card("Recall / F1", f"{match['recall']:.2f} / {match['f1']:.2f}", "Single img", "sky"), unsafe_allow_html=True)

        g1, g2 = st.columns(2)
        with g1:
            st.markdown("**Ground Truth (Roboflow Labels — Emerald)**")
            st.image(gt_canvas, width="stretch")
        with g2:
            st.markdown("**Model Prediction (Orange / Violet)**")
            st.image(pred_canvas, width="stretch")

        with st.expander("🖼️ Batch Test Preview (แสดงผลลัพธ์แบบตาราง เหมือน Lecture Slide 51)", expanded=False):
            n_preview = st.slider("จำนวนภาพที่ต้องการทดสอบพร้อมกัน", 3, 12, 6, 3)
            if st.button("▶️ Run Batch Preview", key="btn_batch_preview"):
                subset = test_images[:n_preview]
                cols = st.columns(3)
                for i, p in enumerate(subset):
                    arr = np.array(Image.open(p).convert("RGB"))
                    ann, dlist, _ = predict_image(
                        model=model,
                        image_rgb=arr,
                        conf=conf_thresh,
                        iou=iou_thresh,
                        imgsz=imgsz,
                        filter_person_only=filter_person_only,
                        box_thickness=box_thickness,
                        show_labels=show_labels,
                        show_conf=show_conf,
                    )
                    with cols[i % 3]:
                        st.image(ann, caption=f"{p.name[:24]}… ({len(dlist)} Person)", width="stretch")

# ===========================================================================
# TAB 4: DATASET OVERVIEW (471 IMAGES)
# ===========================================================================
with tab_dataset:
    if not dataset_stats:
        st.error("ไม่พบ `artifacts/dataset_stats.json` กรุณารัน `python scripts/prepare_dataset.py`")
    else:
        tr = dataset_stats["splits"]["train"]
        va = dataset_stats["splits"]["valid"]
        te = dataset_stats["splits"]["test"]

        st.markdown(
            f"""
            <div class="section-note">
              <b>ชุดข้อมูล People Dataset (v{dataset_stats['version']})</b> —
              <a href="{dataset_stats['source_url']}" target="_blank">{dataset_stats['source_url']}</a><br/>
              License: <b>{dataset_stats['license']}</b> | {dataset_stats['original_classes_note']}
            </div>
            """,
            unsafe_allow_html=True,
        )

        k1, k2, k3, k4 = st.columns(4)
        k1.markdown(kpi_card("จำนวนภาพทั้งหมด", f"{dataset_stats['total_images']}", "416 × 416 px (Auto-Orient)", ""), unsafe_allow_html=True)
        k2.markdown(kpi_card("จำนวนคลาส (Active)", f"{dataset_stats['nc']} (Person)", "จาก 5 คลาสเดิม (ตัด 4)", "purple"), unsafe_allow_html=True)
        k3.markdown(kpi_card("Annotations ทั้งหมด", f"{dataset_stats['total_annotations']:,}", f"เฉลี่ย {dataset_stats['avg_boxes_per_image']} กล่อง/ภาพ", "emerald"), unsafe_allow_html=True)
        k4.markdown(kpi_card("Augmentation", "None", "No augmentations applied", "sky"), unsafe_allow_html=True)

        st.markdown("#### การแบ่งชุดข้อมูล (Dataset Split)")
        st.markdown(
            f"""
            <div class="split-bar">
              <div class="split-train" style="width:{tr['percent']}%">Train {tr['percent']}% ({tr['images']})</div>
              <div class="split-valid" style="width:{va['percent']}%">Valid {va['percent']}% ({va['images']})</div>
              <div class="split-test"  style="width:{te['percent']}%">Test {te['percent']}% ({te['images']})</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        sc1, sc2, sc3 = st.columns(3)
        sc1.markdown(kpi_card("TRAIN SET", f"{tr['images']} Images ({tr['percent']}%)", f"{tr['annotations']:,} annotations ({tr['avg_boxes_per_image']}/img)", ""), unsafe_allow_html=True)
        sc2.markdown(kpi_card("VALID SET", f"{va['images']} Images ({va['percent']}%)", f"{va['annotations']:,} annotations ({va['avg_boxes_per_image']}/img)", "sky"), unsafe_allow_html=True)
        sc3.markdown(kpi_card("TEST SET", f"{te['images']} Images ({te['percent']}%)", f"{te['annotations']:,} annotations ({te['avg_boxes_per_image']}/img)", "purple"), unsafe_allow_html=True)

        pc1, pc2 = st.columns(2)
        with pc1:
            fig_donut = go.Figure(
                data=[
                    go.Pie(
                        labels=[f"Train ({tr['percent']}%)", f"Valid ({va['percent']}%)", f"Test ({te['percent']}%)"],
                        values=[tr["images"], va["images"], te["images"]],
                        hole=0.52,
                        marker=dict(colors=["#D97706", "#0284C7", "#7C3AED"]),
                        textinfo="label+value",
                    )
                ]
            )
            fig_donut.update_layout(title="สัดส่วนภาพตาม Split (Train 69% / Valid 19% / Test 12%)", height=340, margin=dict(l=10, r=10, t=45, b=10))
            st.plotly_chart(fig_donut, width="stretch")

        with pc2:
            bpi_df = pd.DataFrame(
                [
                    {"Objects per Image": int(k), "Image Count": v}
                    for k, v in dataset_stats["boxes_per_image_hist"].items()
                ]
            )
            fig_bpi = px.bar(
                bpi_df,
                x="Objects per Image",
                y="Image Count",
                title="การกระจายจำนวนคนต่อภาพ (Boxes per Image)",
                color_discrete_sequence=["#EA580C"],
            )
            fig_bpi.update_layout(height=340, margin=dict(l=10, r=10, t=45, b=10))
            st.plotly_chart(fig_bpi, width="stretch")

        bc1, bc2 = st.columns(2)
        with bc1:
            fig_area = px.histogram(
                x=dataset_stats["box_areas_norm"],
                nbins=30,
                labels={"x": "Normalized Box Area (w × h)"},
                title="การกระจายขนาดพื้นที่ Bounding Box",
                color_discrete_sequence=["#7C3AED"],
            )
            fig_area.update_layout(height=300, margin=dict(l=10, r=10, t=45, b=10))
            st.plotly_chart(fig_area, width="stretch")
        with bc2:
            fig_ar = px.histogram(
                x=dataset_stats["box_aspect_ratios"],
                nbins=30,
                labels={"x": "Aspect Ratio (Width / Height)"},
                title="การกระจายอัตราส่วนกรอบ (Aspect Ratio)",
                color_discrete_sequence=["#10B981"],
            )
            fig_ar.update_layout(height=300, margin=dict(l=10, r=10, t=45, b=10))
            st.plotly_chart(fig_ar, width="stretch")

        st.divider()
        st.markdown("#### ตัวอย่างภาพในชุดข้อมูล (พร้อม Bounding Box)")
        gc1, gc2, gc3 = st.columns([1.2, 1, 1])
        with gc1:
            gal_split = st.selectbox("เลือก Split", ["train", "valid", "test"], index=0)
        with gc2:
            gal_show_gt = st.checkbox("แสดง Ground Truth Boxes", value=True)
        with gc3:
            gal_count = st.slider("จำนวนภาพตัวอย่าง", 3, 12, 6, 3)

        gal_imgs = list_split_images(gal_split)[:gal_count]
        cols = st.columns(3)
        for i, p in enumerate(gal_imgs):
            arr = np.array(Image.open(p).convert("RGB"))
            if gal_show_gt:
                lbl_p = DATASET_DIR / gal_split / "labels" / f"{p.stem}.txt"
                gboxes = load_yolo_ground_truth(lbl_p, arr.shape[1], arr.shape[0])
                arr = draw_ground_truth(arr, gboxes, box_thickness=2, show_labels=False)
                cap = f"{p.name[:22]}… ({len(gboxes)} Person)"
            else:
                cap = p.name[:26]
            with cols[i % 3]:
                st.image(arr, caption=cap, width="stretch")

# ===========================================================================
# TAB 5: TRAINING & HYPERPARAMETER TUNING
# ===========================================================================
with tab_train:
    if not experiments_data:
        st.warning("ยังไม่พบผลลัพธ์การเทรน (`artifacts/experiments.json`) กรุณารัน `python scripts/train_and_tune.py`")
    else:
        st.markdown(
            f"""
            <div class="section-note">
              🏆 <b>Winning Experiment:</b> <code>{experiments_data['winner_name']}</code> ({experiments_data['winner_label']}) —
              Base model: <code>{experiments_data['base_model']}</code> | Device: <code>{experiments_data['device'].upper()}</code> |
              Image Size: <code>{experiments_data['winner_imgsz']}×{experiments_data['winner_imgsz']}</code>
            </div>
            """,
            unsafe_allow_html=True,
        )

        wv = experiments_data["winner_val"]
        wt = experiments_data["winner_test"]
        t1, t2, t3, t4 = st.columns(4)
        t1.markdown(kpi_card("Val mAP@0.5", f"{wv['map50']:.4f}", f"mAP@0.5:0.95 = {wv['map50_95']:.4f}", ""), unsafe_allow_html=True)
        t2.markdown(kpi_card("Val P / R / F1", f"{wv['precision']:.2f} / {wv['recall']:.2f} / {wv['f1']:.2f}", f"Speed: {wv['inference_ms']:.1f} ms/img", "purple"), unsafe_allow_html=True)
        t3.markdown(kpi_card("Test mAP@0.5", f"{wt['map50']:.4f}", f"mAP@0.5:0.95 = {wt['map50_95']:.4f}", "emerald"), unsafe_allow_html=True)
        t4.markdown(kpi_card("Test P / R / F1", f"{wt['precision']:.2f} / {wt['recall']:.2f} / {wt['f1']:.2f}", f"57 test images", "sky"), unsafe_allow_html=True)

        st.markdown("#### ตารางเปรียบเทียบ Hyperparameter Tuning")
        rows = []
        for r in experiments_data["experiments"]:
            is_win = r["name"] == experiments_data["winner_name"]
            rows.append(
                {
                    "Winner": "🏆" if is_win else "",
                    "Experiment": r["label"],
                    "Optimizer": r["optimizer"],
                    "imgsz": r["imgsz"],
                    "Epochs": r["epochs"],
                    "Batch": r["batch"],
                    "lr0": r["lr0"],
                    "cos_lr": r["cos_lr"],
                    "Val P": r["val"]["precision"],
                    "Val R": r["val"]["recall"],
                    "Val F1": r["val"]["f1"],
                    "Val mAP50": r["val"]["map50"],
                    "Val mAP50-95": r["val"]["map50_95"],
                    "Test mAP50": r["test"]["map50"],
                    "Test mAP50-95": r["test"]["map50_95"],
                    "Speed (ms)": r["val"]["inference_ms"],
                    "Train (s)": r["train_duration_sec"],
                }
            )
        exp_df = pd.DataFrame(rows)
        st.dataframe(exp_df, width="stretch", hide_index=True)

        # Interactive comparison bar chart
        chart_rows = []
        for r in experiments_data["experiments"]:
            for metric_name, val in [
                ("Val Precision", r["val"]["precision"]),
                ("Val Recall", r["val"]["recall"]),
                ("Val F1", r["val"]["f1"]),
                ("Val mAP@0.5", r["val"]["map50"]),
                ("Test mAP@0.5", r["test"]["map50"]),
            ]:
                chart_rows.append({"Experiment": r["label"], "Metric": metric_name, "Score": val})
        fig_cmp = px.bar(
            pd.DataFrame(chart_rows),
            x="Metric",
            y="Score",
            color="Experiment",
            barmode="group",
            title="เปรียบเทียบประสิทธิภาพของแต่ละการทดลอง (Validation & Test)",
            color_discrete_sequence=["#D97706", "#7C3AED", "#0284C7"],
        )
        fig_cmp.update_layout(height=360, yaxis_range=[0, 1.05], margin=dict(l=10, r=10, t=45, b=10))
        st.plotly_chart(fig_cmp, width="stretch")

        # Interactive Loss & Metrics curves from results.csv
        results_csv = BEST_RUN_DIR / "results.csv"
        if results_csv.exists():
            st.markdown("#### Interactive Loss & Metric Curves (`results.csv`)")
            res_df = pd.read_csv(results_csv)
            res_df.columns = [c.strip() for c in res_df.columns]
            fig_lc = make_subplots(
                rows=1,
                cols=2,
                subplot_titles=("Training / Validation Box & Cls Loss", "Validation Metrics by Epoch"),
            )
            for col_name, color in [
                ("train/box_loss", "#EA580C"),
                ("val/box_loss", "#DC2626"),
                ("train/cls_loss", "#7C3AED"),
                ("val/cls_loss", "#2563EB"),
            ]:
                if col_name in res_df.columns:
                    fig_lc.add_trace(
                        go.Scatter(x=res_df["epoch"], y=res_df[col_name], mode="lines+markers", name=col_name, line=dict(color=color)),
                        row=1,
                        col=1,
                    )
            for col_name, color in [
                ("metrics/precision(B)", "#0284C7"),
                ("metrics/recall(B)", "#10B981"),
                ("metrics/mAP50(B)", "#EA580C"),
                ("metrics/mAP50-95(B)", "#7C3AED"),
            ]:
                if col_name in res_df.columns:
                    fig_lc.add_trace(
                        go.Scatter(x=res_df["epoch"], y=res_df[col_name], mode="lines+markers", name=col_name, line=dict(color=color)),
                        row=1,
                        col=2,
                    )
            fig_lc.update_layout(height=360, margin=dict(l=10, r=10, t=45, b=10))
            st.plotly_chart(fig_lc, width="stretch")

        st.divider()
        st.markdown("#### Lecture W06 T12 Evaluation Plots (Winning Model)")

        def _find_plot(directory: Path, stem: str) -> Path | None:
            for ext in (".png", ".svg", ".jpg"):
                cand = directory / f"{stem}{ext}"
                if cand.exists():
                    return cand
            return None

        def _render_plot(fpath: Path, caption: str) -> None:
            if fpath.suffix.lower() == ".svg":
                st.image(fpath.read_text(encoding="utf-8"), caption=caption, width="stretch")
            else:
                st.image(str(fpath), caption=caption, width="stretch")

        plot_specs = [
            ("BoxF1_curve", "F1-Confidence Curve (Slide 42)", "ค่า F1 สมดุลระหว่าง Precision และ Recall ในแต่ละระดับ Confidence"),
            ("BoxP_curve", "Precision-Confidence Curve (Slide 43)", "ความแม่นยำของกรอบที่ทำนาย: TP / (TP + FP)"),
            ("BoxR_curve", "Recall-Confidence Curve (Slide 44)", "ความครบถ้วนในการตรวจจับวัตถุจริง: TP / (TP + FN)"),
            ("BoxPR_curve", "Precision-Recall Curve (Slide 45)", "พื้นที่ใต้กราฟคือค่า mAP@0.5"),
            ("confusion_matrix", "Confusion Matrix (Slide 46)", "เปรียบเทียบคลาสจริง (True) กับที่ทำนาย (Predicted) รวม Background"),
            ("results", "Training & Validation Summary (Slide 47)", "กราฟ Loss และ Metrics ตลอดทุก Epoch จาก Ultralytics"),
            ("val_batch0_pred", "Validation Batch 0 Predictions (Slide 48)", "ตัวอย่างผลทำนายบนชุด Validation"),
            ("val_batch1_pred", "Validation Batch 1 Predictions (Slide 48)", "ตัวอย่างผลทำนายบนชุด Validation (Batch ถัดไป)"),
        ]
        for i in range(0, len(plot_specs), 2):
            c_left, c_right = st.columns(2)
            for col, (stem, title, desc) in zip((c_left, c_right), plot_specs[i : i + 2]):
                fpath = _find_plot(BEST_RUN_DIR, stem)
                with col:
                    if fpath is not None:
                        st.markdown(f"**{title}**")
                        _render_plot(fpath, desc)

        test_cm = _find_plot(BEST_TEST_VAL_DIR, "confusion_matrix")
        test_pr = _find_plot(BEST_TEST_VAL_DIR, "BoxPR_curve")
        if test_cm is not None or test_pr is not None:
            st.divider()
            st.markdown("#### Test Set Evaluation Plots (57 Images)")
            tc1, tc2 = st.columns(2)
            if test_cm is not None:
                with tc1:
                    _render_plot(test_cm, "Test Set Confusion Matrix")
            if test_pr is not None:
                with tc2:
                    _render_plot(test_pr, "Test Set Precision-Recall Curve")

# ===========================================================================
# TAB 6: MODEL EXPORT & WORKFLOW
# ===========================================================================
with tab_export:
    st.markdown("#### Exported Deployment Models")
    ec1, ec2 = st.columns(2)
    pt_size = round(best_pt_path.stat().st_size / (1024 * 1024), 2) if best_pt_path.exists() else 0.0
    onnx_size = round(best_onnx_path.stat().st_size / (1024 * 1024), 2) if best_onnx_path.exists() else 0.0

    with ec1:
        st.markdown(kpi_card("PyTorch Weights", "models/best.pt", f"ขนาดไฟล์: {pt_size:.2f} MB | Flexible imgsz", ""), unsafe_allow_html=True)
        if best_pt_path.exists():
            st.download_button(
                "⬇️ Download best.pt",
                data=best_pt_path.read_bytes(),
                file_name="people_yolo26n_best.pt",
                mime="application/octet-stream",
                width="stretch",
            )
    with ec2:
        st.markdown(kpi_card("Exported ONNX", "models/best.onnx", f"ขนาดไฟล์: {onnx_size:.2f} MB | Fixed imgsz={onnx_imgsz}", "purple"), unsafe_allow_html=True)
        if best_onnx_path.exists():
            st.download_button(
                "⬇️ Download best.onnx",
                data=best_onnx_path.read_bytes(),
                file_name="people_yolo26n_best.onnx",
                mime="application/octet-stream",
                width="stretch",
            )

    st.markdown("#### ⚡ Live Latency Benchmark: PyTorch (`.pt`) vs ONNX (`.onnx`)")
    if st.button("🏃 Run Benchmark on Sample Test Image (5 runs each)"):
        test_imgs = list_split_images("test")
        if not test_imgs or not best_pt_path.exists() or not best_onnx_path.exists():
            st.error("ต้องมีไฟล์ Test Set และโมเดลทั้ง `best.pt` และ `best.onnx`")
        else:
            sample_rgb = np.array(Image.open(test_imgs[0]).convert("RGB"))
            with st.spinner("กำลังวัดความเร็ว PyTorch และ ONNX บน CPU..."):
                pt_m = safe_load_active_model(str(best_pt_path))
                onnx_m = safe_load_active_model(str(best_onnx_path))
                # Warmup
                predict_image(pt_m, sample_rgb, imgsz=onnx_imgsz)
                predict_image(onnx_m, sample_rgb, imgsz=onnx_imgsz)

                pt_times = [predict_image(pt_m, sample_rgb, imgsz=onnx_imgsz)[2] for _ in range(5)]
                onnx_times = [predict_image(onnx_m, sample_rgb, imgsz=onnx_imgsz)[2] for _ in range(5)]

            pt_avg = float(np.mean(pt_times))
            onnx_avg = float(np.mean(onnx_times))
            bench_df = pd.DataFrame(
                [
                    {"Format": "PyTorch (.pt)", "Avg Latency (ms)": round(pt_avg, 2), "Min (ms)": round(min(pt_times), 2), "Max (ms)": round(max(pt_times), 2), "Size (MB)": pt_size},
                    {"Format": "ONNX (.onnx)", "Avg Latency (ms)": round(onnx_avg, 2), "Min (ms)": round(min(onnx_times), 2), "Max (ms)": round(max(onnx_times), 2), "Size (MB)": onnx_size},
                ]
            )
            st.dataframe(bench_df, width="stretch", hide_index=True)
            fig_b = px.bar(
                bench_df,
                x="Format",
                y="Avg Latency (ms)",
                color="Format",
                color_discrete_sequence=["#EA580C", "#7C3AED"],
                title=f"CPU Inference Latency (imgsz={onnx_imgsz})",
            )
            fig_b.update_layout(height=300, showlegend=False, margin=dict(l=10, r=10, t=45, b=10))
            st.plotly_chart(fig_b, width="stretch")

    st.divider()
    st.markdown("#### Project Workflow Summary (BOI-STEM++ / SUT)")
    wf_steps = [
        ("Step 1 • Topic Selection", "เลือกหัวข้อ People Detection เพื่อนับจำนวนและตรวจจับบุคคลจากภาพ/วิดีโอ"),
        ("Step 2 • Data Labeling", "ใช้ People Dataset v1 จาก Roboflow (471 ภาพ, 2,032 กล่อง, Auto-Orient Applied)"),
        ("Step 3 • Model Training", "แบ่งข้อมูล Train 69% (326) / Valid 19% (88) / Test 12% (57) และเทรนด้วย YOLO26n"),
        ("Step 4 • Hyperparameter Tuning", "เปรียบเทียบ 3 ชุดพารามิเตอร์ (SGD, AdamW+Cosine LR, High-Res 512) เพื่อเลือกโมเดลที่ดีที่สุด"),
        ("Step 5 • Model Exporting", "ส่งออกน้ำหนักโมเดลที่ชนะทั้งรูปแบบ PyTorch (`best.pt`) และ ONNX (`best.onnx`)"),
        ("Step 6 • Web Application", "พัฒนา Web App ด้วย Streamlit รองรับ Image, Camera, Video (H.264), Test Explorer และ Analytics"),
    ]
    for i in range(0, len(wf_steps), 3):
        cols = st.columns(3)
        for col, (st_title, st_desc) in zip(cols, wf_steps[i : i + 3]):
            with col:
                st.markdown(f'<div class="workflow-step"><b>{st_title}</b><br/>{st_desc}</div>', unsafe_allow_html=True)

    st.markdown("#### เทรนต่อบน GPU (Google Colab)")
    st.code(
        "# เปิดไฟล์ Train_People_Detection_YOLO26.ipynb บน Google Colab (GPU T4)\n"
        "# เทรน 50-100 epochs แล้วนำ best.pt และ best.onnx มาวางในโฟลเดอร์ models/\n"
        "streamlit run app.py",
        language="bash",
    )
