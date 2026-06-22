import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image
import time
import tempfile
import os

st.set_page_config(
    page_title="Deteksi BISINDO",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Inter:wght@300;400;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    .stApp {
        background: #0d0d0f;
        color: #e8e8e8;
    }
    .main-title {
        font-family: 'Space Mono', monospace;
        font-size: 2.4rem;
        font-weight: 700;
        color: #00ff88;
        letter-spacing: -1px;
        margin-bottom: 0;
    }
    .subtitle {
        font-size: 0.95rem;
        color: #666;
        margin-top: 4px;
        margin-bottom: 32px;
    }
    .metric-box {
        background: #161618;
        border: 1px solid #2a2a2e;
        border-radius: 12px;
        padding: 16px 20px;
        text-align: center;
    }
    .metric-label {
        font-size: 0.75rem;
        color: #555;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .metric-value {
        font-family: 'Space Mono', monospace;
        font-size: 1.6rem;
        font-weight: 700;
        color: #00ff88;
    }
    .detection-tag {
        display: inline-block;
        background: #001a0d;
        border: 1px solid #00ff88;
        border-radius: 6px;
        padding: 4px 12px;
        margin: 4px;
        font-family: 'Space Mono', monospace;
        font-size: 0.85rem;
        color: #00ff88;
    }
    .stSidebar {
        background: #101012 !important;
    }
    .stButton>button {
        background: #00ff88 !important;
        color: #000 !important;
        font-weight: 700 !important;
        border-radius: 8px !important;
        border: none !important;
        padding: 10px 24px !important;
        font-family: 'Space Mono', monospace !important;
        letter-spacing: 0.5px;
        transition: all 0.2s;
    }
    .stButton>button:hover {
        background: #00cc6a !important;
        transform: translateY(-1px);
    }
    div[data-testid="stImage"] img {
        border-radius: 12px;
        border: 1px solid #2a2a2e;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">Deteksi BISINDO</div>', unsafe_allow_html=True)

# sidebar
with st.sidebar:
    st.markdown("### Configurasi")

    model_path = st.text_input(
        "Model path (.pt)",
        value="best.pt",
        # help="Path ke file model YOLOv8 kamu (misal: runs/detect/train/weights/best.pt)"
    )

    confidence = st.slider("Confidence threshold", 0.1, 1.0, 0.5, 0.05)
    iou_thresh = st.slider("IoU threshold", 0.1, 1.0, 0.45, 0.05)

    st.markdown("---")
    st.markdown("### Input")
    source = st.radio(
        "Pilih sumber input",
        ["Webcam", "Upload gambar"],
        index=0
    )

    st.markdown("---")
    show_fps   = st.checkbox("Tampilkan FPS", value=True)
    show_conf  = st.checkbox("Tampilkan confidence score", value=True)
    box_thick  = st.slider("Ketebalan bounding box", 1, 5, 2)


# load model
@st.cache_resource
def load_model(path):
    import pathlib
    pathlib.PosixPath = pathlib.WindowsPath  # ← fix untuk Windows
    return YOLO(path)

model = None
if os.path.exists(model_path):
    try:
        model = load_model(model_path)
        st.sidebar.success(f"Model loaded: `{model_path}`")
    except Exception as e:
        st.sidebar.error(f"Gagal load model: {e}")
else:
    st.sidebar.warning(f"File tidak ditemukan: `{model_path}`")


def predict_frame(frame_bgr, model, conf, iou, show_conf_flag, box_thick):
    results = model.predict(
        source=frame_bgr,
        conf=conf,
        iou=iou,
        verbose=False,
    )[0]

    detections = []
    annotated = frame_bgr.copy()

    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cls_id   = int(box.cls[0])
        score    = float(box.conf[0])
        label    = model.names[cls_id]

        detections.append({"label": label, "confidence": score})

        # bounding box
        color = (0, 255, 136)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, box_thick)

        text = f"{label} {score:.2f}" if show_conf_flag else label
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(annotated, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
        cv2.putText(annotated, text, (x1 + 3, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    return annotated, detections

col_fps, col_det, col_conf = st.columns(3)
fps_ph   = col_fps.empty()
det_ph   = col_det.empty()
conf_ph  = col_conf.empty()

def render_metric(placeholder, label, value):
    placeholder.markdown(f"""
    <div class="metric-box">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
    </div>
    """, unsafe_allow_html=True)

render_metric(fps_ph,  "FPS",        "—")
render_metric(det_ph,  "Detections", "—")
render_metric(conf_ph, "Top Conf",   "—")

st.markdown("---")

# webcam
if source == "Webcam":
    st.markdown("####  Live Camera Feed")

    cam_col, info_col = st.columns([3, 1])

    with cam_col:
        frame_ph = st.empty()

    with info_col:
        st.markdown("**Last detections**")
        det_list_ph = st.empty()

    ctrl1, ctrl2 = st.columns(2)
    start_btn = ctrl1.button("Start", use_container_width=True)
    stop_btn  = ctrl2.button("Stop",  use_container_width=True)

    if "running" not in st.session_state:
        st.session_state.running = False

    if start_btn:
        st.session_state.running = True
    if stop_btn:
        st.session_state.running = False

    if st.session_state.running:
        if model is None:
            st.error("Load model terlebih dahulu!")
            st.session_state.running = False
        else:
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                st.error("Kamera tidak ditemukan. Pastikan webcam terhubung.")
                st.session_state.running = False
            else:
                prev_time = time.time()
                while st.session_state.running:
                    ret, frame = cap.read()
                    if not ret:
                        st.warning("Gagal membaca frame dari kamera.")
                        break

                    annotated, detections = predict_frame(
                        frame, model, confidence, iou_thresh,
                        show_conf, box_thick
                    )

                    # FPS
                    now  = time.time()
                    fps  = 1.0 / (now - prev_time + 1e-9)
                    prev_time = now

                    if show_fps:
                        cv2.putText(annotated, f"FPS: {fps:.1f}", (10, 28),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 136), 2)

                    # Display
                    frame_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                    frame_ph.image(frame_rgb, channels="RGB", use_container_width=True)

                    # Metrics
                    top_conf = f"{max(d['confidence'] for d in detections):.2f}" if detections else "—"
                    render_metric(fps_ph,  "FPS",        f"{fps:.1f}")
                    render_metric(det_ph,  "Detections", str(len(detections)))
                    render_metric(conf_ph, "Top Conf",   top_conf)

                    # Detection list
                    if detections:
                        tags = "".join(
                            f'<span class="detection-tag">{d["label"]} {d["confidence"]:.2f}</span>'
                            for d in detections
                        )
                        det_list_ph.markdown(tags, unsafe_allow_html=True)
                    else:
                        det_list_ph.markdown("*Tidak ada deteksi*")

                cap.release()

# upload gambar
elif source == "Upload gambar":
    st.markdown("#### Upload Gambar")
    uploaded = st.file_uploader("Pilih gambar", type=["jpg", "jpeg", "png", "bmp", "webp"])

    if uploaded and model:
        img_pil = Image.open(uploaded).convert("RGB")
        img_bgr = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

        t0 = time.time()
        annotated, detections = predict_frame(
            img_bgr, model, confidence, iou_thresh, show_conf, box_thick
        )
        inf_time = (time.time() - t0) * 1000

        out_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

        left, right = st.columns(2)
        left.image(img_pil, caption="Original", use_container_width=True)
        right.image(out_rgb, caption="Hasil deteksi", use_container_width=True)

        render_metric(fps_ph,  "Inference",  f"{inf_time:.0f}ms")
        render_metric(det_ph,  "Detections", str(len(detections)))
        top_conf = f"{max(d['confidence'] for d in detections):.2f}" if detections else "—"
        render_metric(conf_ph, "Top Conf",   top_conf)

        if detections:
            st.markdown("**Deteksi:**")
            tags = "".join(
                f'<span class="detection-tag">{d["label"]} {d["confidence"]:.2f}</span>'
                for d in detections
            )
            st.markdown(tags, unsafe_allow_html=True)
    elif uploaded and not model:
        st.error("Load model terlebih dahulu!")

# # upload video
# elif source == "Upload video":
#     st.markdown("#### Upload Video")
#     uploaded_vid = st.file_uploader("Pilih video", type=["mp4", "avi", "mov", "mkv"])

#     if uploaded_vid and model:
#         with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
#             tmp.write(uploaded_vid.read())
#             tmp_path = tmp.name

#         cap = cv2.VideoCapture(tmp_path)
#         total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
#         st.info(f"Total frame: {total_frames}")

#         progress = st.progress(0, text="Memproses video...")
#         frame_ph2 = st.empty()
#         frame_idx = 0

#         while cap.isOpened():
#             ret, frame = cap.read()
#             if not ret:
#                 break

#             annotated, detections = predict_frame(
#                 frame, model, confidence, iou_thresh, show_conf, box_thick
#             )

#             frame_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
#             frame_ph2.image(frame_rgb, channels="RGB", use_container_width=True)

#             frame_idx += 1
#             pct = frame_idx / total_frames if total_frames > 0 else 0
#             progress.progress(pct, text=f"Frame {frame_idx}/{total_frames}")

#             top_conf = f"{max(d['confidence'] for d in detections):.2f}" if detections else "—"
#             render_metric(fps_ph,  "Frame",      str(frame_idx))
#             render_metric(det_ph,  "Detections", str(len(detections)))
#             render_metric(conf_ph, "Top Conf",   top_conf)

#         cap.release()
#         os.unlink(tmp_path)
#         progress.progress(1.0, text="Selesai!")
#     elif uploaded_vid and not model:
#         st.error("Load model terlebih dahulu!")
