import os
from collections import deque
from pathlib import Path

# Ensure Ultralytics settings use workspace directory
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(__file__).resolve().parent / ".ultralytics"))

import cv2
import numpy as np
from PIL import Image
import streamlit as st
import tempfile
import time
from ultralytics import YOLO

st.set_page_config(
    page_title="PPE Compliance Detector",
    page_icon="🦺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CUSTOM VIBRANT INDUSTRIAL CSS THEME
# ==========================================
st.markdown("""
<style>
    /* Gradient Main Title */
    .main-title {
        background: linear-gradient(90deg, #FF6F00 0%, #FFA000 50%, #FFD54F 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.2rem !important;
        font-weight: 800 !important;
        margin-bottom: 0px !important;
    }

    .sub-title {
        color: #94A3B8;
        font-size: 1.05rem;
        margin-bottom: 20px;
    }

    /* Primary Buttons Styling */
    .stButton>button {
        background: linear-gradient(90deg, #FF6F00 0%, #FF8F00 100%) !important;
        color: #FFFFFF !important;
        font-weight: 700 !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 0.55rem 1.2rem !important;
        box-shadow: 0 4px 14px rgba(255, 111, 0, 0.35) !important;
        transition: all 0.3s ease !important;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(255, 111, 0, 0.5) !important;
    }

    /* Tab Highlights */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0px 0px;
        padding: 10px 20px;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background: rgba(255, 111, 0, 0.12) !important;
        border-bottom: 3px solid #FF6F00 !important;
        color: #FF8F00 !important;
    }

    /* Metric Badges in Sidebar */
    .side-metric-card {
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 10px;
        padding: 12px;
        text-align: center;
        margin-bottom: 8px;
    }
    .side-metric-label {
        font-size: 0.75rem;
        font-weight: 700;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .side-metric-value {
        font-size: 1.35rem;
        font-weight: 800;
        color: #38BDF8;
    }

    /* Detection Pill Badges */
    .badge-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 6px 14px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.9rem;
        margin: 4px;
    }
    .badge-helmet { background: rgba(245, 158, 11, 0.2); border: 1px solid #F59E0B; color: #FBBF24; }
    .badge-vest { background: rgba(34, 197, 94, 0.2); border: 1px solid #22C55E; color: #4ADE80; }
    .badge-human { background: rgba(59, 130, 246, 0.2); border: 1px solid #3B82F6; color: #60A5FA; }
    .badge-boots { background: rgba(168, 85, 247, 0.2); border: 1px solid #A855F7; color: #C084FC; }
    .badge-gloves { background: rgba(236, 72, 153, 0.2); border: 1px solid #EC4899; color: #F472B6; }
</style>
""", unsafe_allow_html=True)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_model_baseline.pt"
PERSON_MODEL_PATH = BASE_DIR / "yolov8n.pt"
TRAIN_IMGSZ = 416
PERSON_IMGSZ = 640
PPE_CLASSES = ("helmet", "vest", "boots", "gloves")

# BGR colors matching UI pill badges
CLASS_COLORS_BGR = {
    "human": (246, 130, 59),   # Blue
    "helmet": (11, 158, 245),  # Amber
    "vest": (94, 197, 34),     # Green
    "boots": (247, 85, 168),   # Purple
    "gloves": (153, 72, 236),  # Pink
}


@st.cache_resource
def load_models():
    """Load trained PPE baseline model and optional COCO person verifier."""
    ppe_model = YOLO(str(MODEL_PATH))
    person_model = YOLO(str(PERSON_MODEL_PATH)) if PERSON_MODEL_PATH.exists() else None
    return ppe_model, person_model


if not MODEL_PATH.exists():
    st.error(f"Model file not found at: {MODEL_PATH}")
    st.stop()

model, person_verifier_model = load_models()

# ==========================================
# SIDEBAR: PROJECT SPECIFICATIONS
# ==========================================
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/safety-helmet.png", width=70)
    st.markdown("### 🛡️ PPE Intelligence")
    st.markdown("**BTech Project**: *PPE Compliance Detector Across Camera Viewpoints*")
    st.markdown("---")

    st.markdown("#### ⚙️ Architecture Specs")
    st.markdown("""
    - **Backbone**: YOLOv8 Nano (`yolov8n`)
    - **Weights File**: `best_model_baseline.pt`
    - **Input Size**: 416 x 416 px (Native)
    - **Verification**: Dual-Stage Person Gate
    """)

    st.markdown("#### 📈 Verified Benchmark")
    sb1, sb2 = st.columns(2)
    with sb1:
        st.markdown("""
        <div class="side-metric-card">
            <div class="side-metric-label">mAP @50</div>
            <div class="side-metric-value" style="color: #34D399;">91.6%</div>
        </div>
        <div class="side-metric-card">
            <div class="side-metric-label">Precision</div>
            <div class="side-metric-value" style="color: #38BDF8;">89.5%</div>
        </div>
        """, unsafe_allow_html=True)
    with sb2:
        st.markdown("""
        <div class="side-metric-card">
            <div class="side-metric-label">mAP @50-95</div>
            <div class="side-metric-value" style="color: #A78BFA;">71.4%</div>
        </div>
        <div class="side-metric-card">
            <div class="side-metric-label">Recall</div>
            <div class="side-metric-value" style="color: #FBBF24;">88.9%</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### 📐 Supported Viewpoints")
    st.markdown("""
    - 🟢 **Frontal Angle**: Direct worker ingress
    - 🔵 **Side Profile**: Lateral movement
    - 🟣 **Elevated / Top-Down**: Scaffolding
    - 🟠 **Distant Perimeter**: High-mast CCTV
    """)


# ==========================================
# DETECTION, FILTERING & ACCURACY HELPERS
# ==========================================
def box_overlap_metrics(box_a, box_b):
    """Return (iou, overlap_fraction_of_a, overlap_fraction_of_min) between two xyxy boxes."""
    ix1, iy1 = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    ix2, iy2 = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0, 0.0, 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max((box_a[2] - box_a[0]) * (box_a[3] - box_a[1]), 1e-6)
    area_b = max((box_b[2] - box_b[0]) * (box_b[3] - box_b[1]), 1e-6)
    iou = inter / max(area_a + area_b - inter, 1e-6)
    return iou, inter / area_a, inter / min(area_a, area_b)


def ppe_fits_person(ppe_name, ppe_box, person_box):
    """
    Verify PPE item lies in the anatomically valid region of a person box.
    Prevents floor objects (e.g. yellow safety cones) overlapping a worker's legs
    from being accepted as a 'vest' or 'helmet'.
    """
    cx = (ppe_box[0] + ppe_box[2]) * 0.5
    cy = (ppe_box[1] + ppe_box[3]) * 0.5
    pw = max(person_box[2] - person_box[0], 1e-6)
    ph = max(person_box[3] - person_box[1], 1e-6)
    if not (person_box[0] - pw * 0.12 <= cx <= person_box[2] + pw * 0.12):
        return False

    rel_y = (cy - person_box[1]) / ph
    # If box is clipped at the top edge and short, only lower legs are visible (no torso/head)
    top_cropped_legs = (person_box[1] <= 5 and (ph / pw) < 1.35)
    if ppe_name == "helmet":
        return (not top_cropped_legs) and (-0.15 <= rel_y <= 0.42)
    if ppe_name == "vest":
        return (not top_cropped_legs) and (0.10 <= rel_y <= 0.65)
    if ppe_name == "boots":
        return 0.55 <= rel_y <= 1.15
    return -0.10 <= rel_y <= 1.10


def apply_clahe_lighting(frame_bgr):
    """Boost local contrast on luminance channel for dim or backlit live streams."""
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_ch)
    return cv2.cvtColor(cv2.merge((l_enhanced, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


class TemporalDetectionSmoother:
    """Suppress single-frame ghost detections in video and live webcam streams."""

    def __init__(self, history_len=3, high_conf=0.55, match_iou=0.20):
        self.history = deque(maxlen=history_len)
        self.high_conf = high_conf
        self.match_iou = match_iou

    def update_and_filter(self, detections):
        """Keep high-confidence detections or detections confirmed across recent frames."""
        if not self.history:
            self.history.append(detections)
            return detections

        kept = []
        for det in detections:
            if det["conf"] >= self.high_conf:
                kept.append(det)
                continue

            # Accept lower-confidence detection only if it matches a recent frame
            confirmed = any(
                prev["name"] == det["name"] and box_overlap_metrics(det["xyxy"], prev["xyxy"])[0] >= self.match_iou
                for past_frame in self.history
                for prev in past_frame
            )
            if confirmed:
                kept.append(det)

        self.history.append(detections)
        return kept


def detect_ppe_frame(
    frame_bgr,
    ppe_model,
    person_model,
    conf_thresh=0.35,
    ppe_imgsz=TRAIN_IMGSZ,
    use_smart_filter=True,
    use_person_verify=True,
    use_lighting_boost=False,
    smoother=None,
    cached_coco_persons=None,
):
    """
    Run YOLOv8 PPE inference with optional dual-stage human verification,
    optional cached COCO person detections (for higher FPS), and temporal smoothing.
    Returns (detections, coco_persons_used).
    """
    infer_frame = apply_clahe_lighting(frame_bgr) if use_lighting_boost else frame_bgr

    ppe_result = ppe_model.predict(
        source=infer_frame,
        conf=float(conf_thresh),
        imgsz=ppe_imgsz,
        iou=0.45,
        verbose=False
    )[0]

    raw_items = []
    for box in ppe_result.boxes:
        cid = int(box.cls[0])
        raw_items.append({
            "name": ppe_model.names[cid],
            "conf": float(box.conf[0]),
            "xyxy": box.xyxy[0].tolist(),
        })

    detections = []
    coco_persons = cached_coco_persons
    if use_person_verify and person_model is not None:
        if coco_persons is None:
            person_result = person_model.predict(
                source=infer_frame,
                conf=0.35,
                imgsz=PERSON_IMGSZ,
                iou=0.45,
                classes=[0],
                verbose=False
            )[0]
            coco_persons = [
                (b.xyxy[0].tolist(), float(b.conf[0]))
                for b in person_result.boxes
            ]

        verified_humans = []
        covered_coco_indices = set()
        # 1. Keep PPE 'human' detections only when backed by an actual COCO person
        for item in raw_items:
            if item["name"] != "human":
                continue
            best_j = -1
            best_iou = 0.0
            for j, (p_box, _) in enumerate(coco_persons):
                iou, frac_a, _ = box_overlap_metrics(item["xyxy"], p_box)
                if iou >= 0.15 and frac_a >= 0.25 and iou > best_iou:
                    best_iou = iou
                    best_j = j
            if best_j >= 0:
                verified_humans.append(item)
                covered_coco_indices.add(best_j)

        # 2. Recover workers missed by the 15-epoch PPE model without duplicating matched COCO persons
        for j, (p_box, p_conf) in enumerate(coco_persons):
            if p_conf < 0.35 or j in covered_coco_indices:
                continue
            already_covered = any(
                iou >= 0.20 or frac_min >= 0.45
                for h_item in verified_humans
                for iou, _, frac_min in [box_overlap_metrics(p_box, h_item["xyxy"])]
            )
            if not already_covered:
                verified_humans.append({
                    "name": "human",
                    "conf": p_conf,
                    "xyxy": p_box,
                })

        # 3. Deduplicate overlapping human boxes (prevents double-counting in group scenes)
        verified_humans.sort(key=lambda d: d["conf"], reverse=True)
        deduped_humans = []
        for h_item in verified_humans:
            if not any(
                iou >= 0.35 or frac_min >= 0.60
                for kept in deduped_humans
                for iou, _, frac_min in [box_overlap_metrics(h_item["xyxy"], kept["xyxy"])]
            ):
                deduped_humans.append(h_item)

        detections.extend(deduped_humans)
        verified_human_boxes = [h["xyxy"] for h in deduped_humans]

        # 3. Anchor PPE items (vest, boots, helmet, gloves) to anatomically valid worker zones
        for item in raw_items:
            if item["name"] == "human":
                continue
            if not use_smart_filter:
                detections.append(item)
            elif any(ppe_fits_person(item["name"], item["xyxy"], h_box) for h_box in verified_human_boxes):
                detections.append(item)

    elif use_smart_filter:
        # Geometry-only fallback when COCO person gate is disabled
        ppe_items = [it for it in raw_items if it["name"] in PPE_CLASSES]
        human_boxes = []
        for it in raw_items:
            if it["name"] == "human":
                has_ppe = any(ppe_fits_person(p["name"], p["xyxy"], it["xyxy"]) for p in ppe_items)
                if it["conf"] >= 0.55 or has_ppe:
                    detections.append(it)
                    human_boxes.append(it["xyxy"])
        for it in raw_items:
            if it["name"] != "human":
                if human_boxes and any(ppe_fits_person(it["name"], it["xyxy"], hb) for hb in human_boxes):
                    detections.append(it)
    else:
        detections = raw_items

    if smoother is not None:
        detections = smoother.update_and_filter(detections)

    return detections, coco_persons


def encode_preview_jpeg(frame_bgr, target_width, quality=75):
    """Downscale large frames and encode as lightweight JPEG bytes to eliminate WebSocket/PNG lag."""
    h, w = frame_bgr.shape[:2]
    if w > target_width:
        new_h = max(1, int(round(h * (target_width / float(w)))))
        frame_bgr = cv2.resize(frame_bgr, (target_width, new_h), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if ok:
        return buf.tobytes()
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)


def draw_detections(frame_bgr, detections):
    """Render crisp, color-coded bounding boxes with class labels and confidence scores."""
    annotated = frame_bgr.copy()
    h, w = annotated.shape[:2]
    scale_base = max(w, h)
    thickness = max(2, int(round(scale_base / 320)))
    font_scale = max(0.50, min(1.0, scale_base / 950.0))
    font_thick = max(1, thickness - 1)

    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det["xyxy"]]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        color = CLASS_COLORS_BGR.get(det["name"], (255, 180, 0))

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

        label = f"{det['name']} {det['conf']:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thick)
        pad_y = 6
        label_top = max(0, y1 - th - pad_y * 2)
        cv2.rectangle(annotated, (x1, label_top), (min(w - 1, x1 + tw + 10), label_top + th + pad_y * 2), color, -1)
        cv2.putText(
            annotated,
            label,
            (x1 + 5, label_top + th + pad_y - baseline // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            font_thick,
            cv2.LINE_AA
        )

    return annotated


def summarize_detections(detections):
    """Compute per-class counts and average confidence from detection list."""
    counts = {"human": 0, "helmet": 0, "vest": 0, "boots": 0, "gloves": 0}
    items = []
    for det in detections:
        cname = det["name"]
        if cname in counts:
            counts[cname] += 1
        items.append((cname, det["conf"]))
    items.sort(key=lambda x: x[1], reverse=True)
    avg_conf = (sum(c for _, c in items) / len(items) * 100.0) if items else 0.0
    return counts, items, avg_conf


def render_color_kpi(icon, label, value, bg_gradient, border_color, text_color):
    return f"""
    <div style="background: {bg_gradient}; border: 1.5px solid {border_color}; border-radius: 12px; padding: 12px 14px; text-align: center; box-shadow: 0 4px 15px rgba(0,0,0,0.15); margin-bottom: 12px;">
        <div style="font-size: 26px; line-height: 1;">{icon}</div>
        <div style="font-size: 12px; font-weight: 700; color: #94A3B8; text-transform: uppercase; letter-spacing: 0.5px; margin-top: 6px;">{label}</div>
        <div style="font-size: 28px; font-weight: 800; color: {text_color}; line-height: 1.2; margin-top: 2px;">{value}</div>
    </div>
    """


def compliance_banner_html(counts, avg_conf, fps=None):
    """Build compact live compliance banner for video and webcam tabs."""
    workers = counts["human"]
    helmets = counts["helmet"]
    vests = counts["vest"]
    total = sum(counts.values())
    meta = f"Avg Confidence: <b>{avg_conf:.1f}%</b>" if total > 0 else "Accuracy Guard Active"
    if fps is not None:
        meta += f" &bull; Speed: <b>{fps:.1f} FPS</b>"

    if workers > 0 and helmets >= workers and vests >= workers:
        return f"""
        <div style="background: rgba(16, 185, 129, 0.2); border: 1.5px solid #10B981; border-radius: 10px; padding: 10px 14px; margin-top: 8px; text-align: center;">
            <span style="color: #34D399; font-weight: 800;">✅ COMPLIANT</span>
            <span style="color: #A7F3D0; font-size: 13px;"> &bull; {workers} worker(s) equipped ({helmets} helmet, {vests} vest) &bull; {meta}</span>
        </div>
        """
    if workers > 0:
        return f"""
        <div style="background: rgba(239, 68, 68, 0.2); border: 1.5px solid #EF4444; border-radius: 10px; padding: 10px 14px; margin-top: 8px; text-align: center;">
            <span style="color: #F87171; font-weight: 800;">🚨 PPE VIOLATION</span>
            <span style="color: #FECACA; font-size: 13px;"> &bull; {workers} worker(s), only {helmets} helmet(s) &amp; {vests} vest(s) &bull; {meta}</span>
        </div>
        """
    return f"""
    <div style="background: rgba(56, 189, 248, 0.14); border: 1.5px solid #38BDF8; border-radius: 10px; padding: 10px 14px; margin-top: 8px; text-align: center;">
        <span style="color: #38BDF8; font-weight: 700;">🟢 AREA CLEAR — NO HUMAN PRESENT</span>
        <span style="color: #BAE6FD; font-size: 13px;"> &bull; False PPE/background artifacts suppressed &bull; {meta}</span>
    </div>
    """


def open_camera_low_latency(camera_index, width=640, height=480):
    """Open webcam with Windows DirectShow low-latency settings and safe cross-platform fallback."""
    if os.name == "nt":
        cap = cv2.VideoCapture(int(camera_index), cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(int(camera_index))
    else:
        cap = cv2.VideoCapture(int(camera_index))
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


# ==========================================
# MAIN HEADER
# ==========================================
st.markdown('<div class="main-title">🦺 PPE Compliance Monitoring System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">AI-Powered Construction Worker Safety Surveillance Across Camera Angles</div>', unsafe_allow_html=True)

tab_upload, tab_video, tab_webcam = st.tabs(["📁 Image Inspection & Audit", "🎬 Video File Surveillance", "📹 Real-Time Live Stream Surveillance"])

# ==========================================
# TAB 1: IMAGE UPLOAD & AUDIT
# ==========================================
with tab_upload:
    col_input, col_ctrl = st.columns([2, 1])
    with col_input:
        uploaded_file = st.file_uploader(
            "Upload Workplace / Construction Site Image",
            type=["jpg", "jpeg", "png"],
            key="file_uploader"
        )
    with col_ctrl:
        upload_conf = st.slider(
            "Detection Confidence Threshold",
            min_value=0.10,
            max_value=1.0,
            value=0.35,
            step=0.05,
            key="upload_conf_slider",
            help="Higher values eliminate false background artifacts (such as poles and scaffolding)."
        )
        img_display_size = st.slider(
            "Image Display Size (Width px)",
            min_value=250,
            max_value=600,
            value=360,
            step=20,
            key="img_display_size",
            help="Control preview image size (smaller width for compact layout)."
        )
        use_smart_filter = st.checkbox(
            "Smart False-Positive Filter",
            value=True,
            key="upload_smart_filter",
            help="Discards orphan objects (e.g. safety cones, poles, scaffolding) with no worker present."
        )
        use_img_person_verify = st.checkbox(
            "AI Human Cross-Verification",
            value=True,
            key="upload_person_verify",
            help="Uses YOLOv8 person gate to block non-human false positives and catch distant workers."
        )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")

        col_img1, col_img2 = st.columns(2)
        with col_img1:
            st.markdown("#### 📷 Original Image")
            st.image(image, width=img_display_size)
            detect_btn = st.button("🚀 Run Safety Compliance Audit", key="detect_image_btn", use_container_width=True)

        with col_img2:
            st.markdown("#### 🎯 AI Safety Assessment")
            if detect_btn:
                frame_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
                img_ppe_sz = 640 if max(frame_bgr.shape[:2]) >= 900 else TRAIN_IMGSZ
                detections, _ = detect_ppe_frame(
                    frame_bgr,
                    model,
                    person_verifier_model,
                    conf_thresh=upload_conf,
                    ppe_imgsz=img_ppe_sz,
                    use_smart_filter=use_smart_filter,
                    use_person_verify=use_img_person_verify,
                )
                plotted_image = cv2.cvtColor(draw_detections(frame_bgr, detections), cv2.COLOR_BGR2RGB)
                st.image(plotted_image, width=img_display_size)

                counts, detected_items, _ = summarize_detections(detections)

                st.markdown("---")
                st.markdown("#### 📊 Site Safety Telemetry")

                # Colorful KPI Cards
                kpi1, kpi2, kpi3, kpi4 = st.columns(4)
                with kpi1:
                    st.markdown(render_color_kpi("👷", "Workers", counts["human"], "linear-gradient(135deg, rgba(30, 58, 138, 0.4), rgba(59, 130, 246, 0.15))", "#3B82F6", "#60A5FA"), unsafe_allow_html=True)
                with kpi2:
                    st.markdown(render_color_kpi("🪖", "Helmets", counts["helmet"], "linear-gradient(135deg, rgba(180, 83, 9, 0.4), rgba(245, 158, 11, 0.15))", "#F59E0B", "#FBBF24"), unsafe_allow_html=True)
                with kpi3:
                    st.markdown(render_color_kpi("🦺", "Vests", counts["vest"], "linear-gradient(135deg, rgba(21, 128, 61, 0.4), rgba(34, 197, 94, 0.15))", "#22C55E", "#4ADE80"), unsafe_allow_html=True)
                with kpi4:
                    st.markdown(render_color_kpi("📦", "Total Items", len(detections), "linear-gradient(135deg, rgba(109, 40, 217, 0.4), rgba(139, 92, 246, 0.15))", "#8B5CF6", "#C084FC"), unsafe_allow_html=True)

                # Dynamic Color-coded Compliance Status Banner
                workers = counts["human"]
                helmets = counts["helmet"]
                vests = counts["vest"]

                if workers > 0 and helmets >= workers and vests >= workers:
                    st.markdown("""
                    <div style="background: linear-gradient(135deg, rgba(16, 185, 129, 0.25), rgba(5, 150, 105, 0.15)); border: 2px solid #10B981; border-radius: 12px; padding: 16px 20px; margin: 15px 0; box-shadow: 0 4px 20px rgba(16, 185, 129, 0.2);">
                        <div style="font-size: 18px; font-weight: 800; color: #34D399;">
                            ✅ STATUS: FULLY COMPLIANT
                        </div>
                        <div style="font-size: 14px; color: #A7F3D0; margin-top: 4px;">
                            All detected workers are fully equipped with mandatory hardhats and high-visibility safety vests.
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                elif workers > 0 and (helmets < workers or vests < workers):
                    st.markdown(f"""
                    <div style="background: linear-gradient(135deg, rgba(239, 68, 68, 0.25), rgba(220, 38, 38, 0.15)); border: 2px solid #EF4444; border-radius: 12px; padding: 16px 20px; margin: 15px 0; box-shadow: 0 4px 20px rgba(239, 68, 68, 0.2);">
                        <div style="font-size: 18px; font-weight: 800; color: #F87171;">
                            🚨 STATUS: PPE SAFETY VIOLATION DETECTED
                        </div>
                        <div style="font-size: 14px; color: #FECACA; margin-top: 4px;">
                            Detected <b>{workers}</b> worker(s), but verified only <b>{helmets}</b> helmet(s) and <b>{vests}</b> vest(s). Safety audit protocol violated.
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                elif len(detections) > 0 and workers == 0:
                    st.markdown("""
                    <div style="background: linear-gradient(135deg, rgba(56, 189, 248, 0.2), rgba(14, 165, 233, 0.1)); border: 1.5px solid #38BDF8; border-radius: 12px; padding: 14px 18px; margin: 15px 0;">
                        <div style="font-size: 16px; font-weight: 700; color: #38BDF8;">
                            ℹ️ PPE Gear Recognized
                        </div>
                        <div style="font-size: 13px; color: #BAE6FD;">
                            Safety equipment identified in frame without direct full-body worker association.
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.warning("⚠️ No personnel or PPE equipment detected in this frame.")

                with st.expander("📋 Object Confidence Breakdown (Color Badges)", expanded=True):
                    if detected_items:
                        badge_html = "<div style='display: flex; flex-wrap: wrap; gap: 8px; margin-top: 6px;'>"
                        for cname, conf in detected_items:
                            css_class = f"badge-{cname}" if cname in ["helmet", "vest", "human", "boots", "gloves"] else "badge-human"
                            icon = "🪖" if cname == "helmet" else "🦺" if cname == "vest" else "👷" if cname == "human" else "👢" if cname == "boots" else "🧤"
                            badge_html += f"<div class='badge-pill {css_class}'>{icon} {cname.capitalize()} &bull; {conf * 100:.1f}%</div>"
                        badge_html += "</div>"
                        st.markdown(badge_html, unsafe_allow_html=True)
                    else:
                        st.write("No items detected at current threshold.")
            else:
                st.info("Upload an image and click **'Run Safety Compliance Audit'** to view the colorized assessment.")

# ==========================================
# TAB 2: VIDEO FILE SURVEILLANCE
# ==========================================
with tab_video:
    st.subheader("🎬 Construction Site Video Surveillance & Audit")
    st.caption("Upload recorded workplace CCTV footage or site video to perform automated PPE safety compliance audit.")

    if "video_processing" not in st.session_state:
        st.session_state.video_processing = False

    v_col1, v_col2 = st.columns([2, 1])
    with v_col1:
        uploaded_video = st.file_uploader(
            "Upload Site Video Footage (MP4, AVI, MOV, MKV)",
            type=["mp4", "avi", "mov", "mkv"],
            key="video_uploader"
        )
    with v_col2:
        video_conf = st.slider(
            "Video Detection Confidence",
            min_value=0.10,
            max_value=1.0,
            value=0.35,
            step=0.05,
            key="video_conf_slider",
            help="Higher threshold reduces false positives on distant background objects."
        )
        video_speed = st.selectbox(
            "Playback & Audit Speed",
            options=["0.5x (Slow Motion)", "1.0x (Normal)", "1.5x (Fast)", "2.0x (Hyper Fast)"],
            index=1,
            key="video_speed_select",
            help="Control playback speed or accelerate processing on long CCTV footage."
        )
        video_display_width = st.slider(
            "Video Player Size (Width px)",
            min_value=400,
            max_value=900,
            value=640,
            step=40,
            key="video_player_width",
            help="Adjust player size to normal/compact display."
        )
        use_video_filter = st.checkbox(
            "Smart False-Positive Filter",
            value=True,
            key="video_smart_filter",
            help="Blocks cones, poles, and ladders from triggering false human or vest alerts."
        )
        use_video_person_verify = st.checkbox(
            "AI Human Cross-Verification",
            value=True,
            key="video_person_verify",
            help="Prevents detections when no real human is present in the video frame."
        )
        use_video_smoothing = st.checkbox(
            "Temporal Anti-Flicker Filter",
            value=True,
            key="video_temporal_smooth",
            help="Eliminates 1-frame ghost detections across consecutive frames."
        )

    if uploaded_video is not None:
        safe_name = Path(uploaded_video.name).stem
        out_dir = BASE_DIR / "saved_videos"
        saved_file = out_dir / f"detected_{safe_name}.mp4"

        v_btn1, v_btn2 = st.columns(2)
        with v_btn1:
            if st.button("▶️ Process & Play Video", use_container_width=True, key="start_video_btn"):
                st.session_state.video_processing = True
        with v_btn2:
            if st.button("⏹️ Stop Video", use_container_width=True, key="stop_video_btn"):
                st.session_state.video_processing = False

        if saved_file.exists() and saved_file.stat().st_size > 0:
            with open(saved_file, "rb") as f:
                st.download_button(
                    label=f"⬇️ Download Processed Video ({saved_file.name})",
                    data=f.read(),
                    file_name=saved_file.name,
                    mime="video/mp4",
                    use_container_width=True,
                    key=f"download_{safe_name}"
                )

        v_disp_col1, v_disp_col2, v_disp_col3 = st.columns([1, 6, 1])
        with v_disp_col2:
            v_display = st.empty()
        v_status = st.empty()
        v_progress = st.empty()
        v_metrics = st.empty()
        v_compliance = st.empty()

        if st.session_state.video_processing:
            uploaded_video.seek(0)
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            tfile.write(uploaded_video.read())
            temp_video_path = tfile.name
            tfile.close()

            cap = cv2.VideoCapture(temp_video_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            if fps <= 0 or fps > 60:
                fps = 25.0

            out_dir.mkdir(parents=True, exist_ok=True)
            out_video_path = out_dir / f"detected_{safe_name}.mp4"

            writer = None
            if width > 0 and height > 0:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(out_video_path), fourcc, fps, (width, height))
                if not writer.isOpened():
                    writer.release()
                    writer = None

            curr_frame = 0
            processed_count = 0
            cached_persons = None
            video_ppe_sz = 640 if max(width, height) >= 900 else TRAIN_IMGSZ
            smoother = TemporalDetectionSmoother() if use_video_smoothing else None

            # Playback speed pacing (smart target dt — never adds unnecessary sleep on CPU)
            if "0.5x" in video_speed:
                frame_step = 1
                target_dt = 1.0 / max(fps * 0.5, 1.0)
            elif "1.0x" in video_speed:
                frame_step = 1
                target_dt = 1.0 / max(fps, 1.0)
            elif "1.5x" in video_speed:
                frame_step = 1
                target_dt = 0.0
            elif "2.0x" in video_speed:
                frame_step = 2  # Skips every alternate frame for 2x faster CPU processing
                target_dt = 0.0
            else:
                frame_step = 1
                target_dt = 1.0 / max(fps, 1.0)

            v_status.markdown("""
            <div style="background: rgba(56, 189, 248, 0.15); border: 1.5px solid #38BDF8; border-radius: 8px; padding: 10px 14px; margin: 8px 0; color: #38BDF8; font-weight: 600;">
                🎬 <b>Video Surveillance Active</b> &bull; Dual-stage human verification &amp; PPE tracking active...
            </div>
            """, unsafe_allow_html=True)

            try:
                while st.session_state.video_processing and cap.isOpened():
                    t_start = time.perf_counter()
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        break

                    curr_frame += 1

                    if frame_step > 1 and (curr_frame % frame_step != 0):
                        continue

                    processed_count += 1
                    # Refresh COCO person gate every 2nd processed frame for ~2x faster CPU FPS
                    use_cache = cached_persons if (processed_count % 2 == 0 and cached_persons is not None) else None

                    detections, cached_persons = detect_ppe_frame(
                        frame,
                        model,
                        person_verifier_model,
                        conf_thresh=video_conf,
                        ppe_imgsz=video_ppe_sz,
                        use_smart_filter=use_video_filter,
                        use_person_verify=use_video_person_verify,
                        smoother=smoother,
                        cached_coco_persons=use_cache,
                    )

                    annotated_bgr = draw_detections(frame, detections)

                    # Write full-resolution annotated frame to saved video file
                    if writer is not None:
                        writer.write(annotated_bgr)

                    v_display.image(encode_preview_jpeg(annotated_bgr, video_display_width), width=video_display_width)

                    elapsed = time.perf_counter() - t_start
                    if target_dt > elapsed:
                        time.sleep(target_dt - elapsed)

                    proc_fps = 1.0 / max(time.perf_counter() - t_start, 1e-4)

                    if total_frames > 0 and (processed_count % 2 == 1 or curr_frame >= total_frames):
                        prog_val = min(curr_frame / total_frames, 1.0)
                        v_progress.progress(prog_val, text=f"Processing Frame: {curr_frame} / {total_frames} ({prog_val*100:.1f}%)")

                    if processed_count % 2 == 1:
                        v_counts, _, v_avg_conf = summarize_detections(detections)

                        v_metrics.markdown(f"""
                        <div style="display: flex; gap: 12px; justify-content: center; margin-top: 10px;">
                            <span class="badge-pill badge-human">👷 Workers: {v_counts['human']}</span>
                            <span class="badge-pill badge-helmet">🪖 Helmets: {v_counts['helmet']}</span>
                            <span class="badge-pill badge-vest">🦺 Vests: {v_counts['vest']}</span>
                            <span class="badge-pill badge-boots">📦 Total: {len(detections)}</span>
                        </div>
                        """, unsafe_allow_html=True)
                        v_compliance.markdown(compliance_banner_html(v_counts, v_avg_conf, fps=proc_fps), unsafe_allow_html=True)

                if curr_frame >= total_frames and total_frames > 0:
                    v_status.success(f"✅ Video processing complete! Saved to: `{out_video_path}`")
            except Exception as e:
                v_status.error(f"❌ Video error: {str(e)}")
            finally:
                cap.release()
                if writer is not None:
                    writer.release()
                if Path(temp_video_path).exists():
                    try:
                        os.unlink(temp_video_path)
                    except Exception:
                        pass
                st.session_state.video_processing = False
    else:
        st.info("Upload an MP4, AVI, or MOV video file to audit safety compliance across recorded footage.")

# ==========================================
# TAB 3: LIVE WEBCAM SURVEILLANCE
# ==========================================
with tab_webcam:
    st.subheader("📹 Real-Time Live Stream Safety Surveillance")
    st.caption("High-accuracy real-time streaming feed with dual-stage human verification, contrast boost, and anti-flicker stabilization.")

    if "webcam_running" not in st.session_state:
        st.session_state.webcam_running = False

    w_ctrl1, w_ctrl2, w_ctrl3 = st.columns([1, 1, 1])
    with w_ctrl1:
        camera_index = st.number_input(
            "Camera Device Index",
            min_value=0,
            max_value=10,
            value=0,
            step=1,
            key="webcam_index",
            help="Use 0 for built-in laptop camera, 1 or 2 for external USB/DroidCam camera."
        )
    with w_ctrl2:
        webcam_conf = st.slider(
            "Live Stream Confidence",
            min_value=0.10,
            max_value=1.0,
            value=0.40,
            step=0.05,
            key="webcam_conf_slider",
            help="Default 0.40 suppresses noisy webcam detections."
        )
    with w_ctrl3:
        use_webcam_filter = st.checkbox(
            "Smart False-Positive Filter",
            value=True,
            key="webcam_smart_filter",
            help="Blocks cones, ladders, and background poles when no worker wears them."
        )
        use_webcam_person_verify = st.checkbox(
            "AI Human Cross-Verification",
            value=True,
            key="webcam_person_verify",
            help="Verifies workers with YOLOv8 person detection for higher live-stream accuracy."
        )

    w_opt1, w_opt2, w_opt3 = st.columns(3)
    with w_opt1:
        use_webcam_smoothing = st.checkbox(
            "Temporal Anti-Flicker Stabilization",
            value=True,
            key="webcam_temporal_smooth",
            help="Requires low-confidence boxes to persist across frames, preventing flickering."
        )
    with w_opt2:
        use_webcam_clahe = st.checkbox(
            "Auto Lighting & Contrast Boost (CLAHE)",
            value=True,
            key="webcam_clahe_boost",
            help="Improves helmet, vest, and human recognition under dim or harsh webcam lighting."
        )
    with w_opt3:
        webcam_perf_mode = st.selectbox(
            "Live FPS Mode",
            options=["⚡ High FPS (Fastest)", "⚖️ Balanced (Recommended)", "🎯 Max Accuracy"],
            index=0,
            key="webcam_perf_mode",
            help="High FPS caches person verification every 4 frames & uses 320px PPE inference; Balanced uses 416px + 2-frame cache."
        )

    btn_col1, btn_col2 = st.columns(2)
    with btn_col1:
        if st.button("▶️ Start Live Stream", use_container_width=True, key="start_cam_btn"):
            st.session_state.webcam_running = True
    with btn_col2:
        if st.button("⏹️ Stop Stream", use_container_width=True, key="stop_cam_btn"):
            st.session_state.webcam_running = False

    w_disp_col1, w_disp_col2, w_disp_col3 = st.columns([1, 6, 1])
    with w_disp_col2:
        video_placeholder = st.empty()
    status_placeholder = st.empty()
    live_metric_placeholder = st.empty()
    live_compliance_placeholder = st.empty()

    if st.session_state.webcam_running:
        if "High FPS" in webcam_perf_mode:
            live_ppe_imgsz, coco_interval, ppe_interval, cam_w, cam_h = 320, 4, 2, 640, 480
        elif "Balanced" in webcam_perf_mode:
            live_ppe_imgsz, coco_interval, ppe_interval, cam_w, cam_h = TRAIN_IMGSZ, 2, 1, 640, 480
        else:
            live_ppe_imgsz, coco_interval, ppe_interval, cam_w, cam_h = TRAIN_IMGSZ, 1, 1, 1280, 720

        cap = open_camera_low_latency(camera_index, width=cam_w, height=cam_h)

        if not cap.isOpened():
            status_placeholder.error(
                f"❌ Error: Unable to access camera device at index {camera_index}. "
                "Ensure your camera is connected and no other app (e.g. Zoom, Teams) is using it. "
                "(Note: Live local webcam requires running locally; on cloud deployments, use Image or Video tabs.)"
            )
            st.session_state.webcam_running = False
        else:
            status_placeholder.markdown("""
            <div style="background: rgba(34, 197, 94, 0.15); border: 1.5px solid #22C55E; border-radius: 8px; padding: 10px 14px; margin: 8px 0; color: #4ADE80; font-weight: 600;">
                🟢 <b>Live Camera Feed Active</b> &bull; Low-latency capture with dual-stage PPE accuracy guard
            </div>
            """, unsafe_allow_html=True)
            live_smoother = TemporalDetectionSmoother() if use_webcam_smoothing else None
            live_frame_idx = 0
            live_cached_persons = None
            last_detections = []
            last_counts = None
            try:
                while st.session_state.webcam_running:
                    t_start = time.perf_counter()
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        status_placeholder.warning("⚠️ Warning: Failed to retrieve camera frame.")
                        break

                    live_frame_idx += 1
                    run_infer = (ppe_interval == 1) or (live_frame_idx % ppe_interval == 1) or not last_detections
                    if run_infer:
                        use_cache = (
                            live_cached_persons
                            if (coco_interval > 1 and live_frame_idx % coco_interval != 1 and live_cached_persons is not None)
                            else None
                        )
                        detections, live_cached_persons = detect_ppe_frame(
                            frame,
                            model,
                            person_verifier_model,
                            conf_thresh=webcam_conf,
                            ppe_imgsz=live_ppe_imgsz,
                            use_smart_filter=use_webcam_filter,
                            use_person_verify=use_webcam_person_verify,
                            use_lighting_boost=use_webcam_clahe,
                            smoother=live_smoother,
                            cached_coco_persons=use_cache,
                        )
                        last_detections = detections
                    else:
                        detections = last_detections

                    annotated_bgr = draw_detections(frame, detections)
                    video_placeholder.image(
                        encode_preview_jpeg(annotated_bgr, 640),
                        width=640
                    )

                    live_fps = 1.0 / max(time.perf_counter() - t_start, 1e-4)
                    w_counts, _, w_avg_conf = summarize_detections(detections)
                    if (w_counts != last_counts) or (live_frame_idx % 6 == 1):
                        last_counts = w_counts
                        live_metric_placeholder.markdown(f"""
                        <div style="display: flex; gap: 12px; justify-content: center; margin-top: 10px;">
                            <span class="badge-pill badge-human">👷 Workers: {w_counts['human']}</span>
                            <span class="badge-pill badge-helmet">🪖 Helmets: {w_counts['helmet']}</span>
                            <span class="badge-pill badge-vest">🦺 Vests: {w_counts['vest']}</span>
                            <span class="badge-pill badge-boots">📦 Total: {len(detections)}</span>
                        </div>
                        """, unsafe_allow_html=True)
                        live_compliance_placeholder.markdown(
                            compliance_banner_html(w_counts, w_avg_conf, fps=live_fps),
                            unsafe_allow_html=True
                        )

            except Exception as e:
                status_placeholder.error(f"❌ Stream error: {str(e)}")
            finally:
                cap.release()
                video_placeholder.empty()
                live_metric_placeholder.empty()
                live_compliance_placeholder.empty()
                status_placeholder.markdown("""
                <div style="background: rgba(148, 163, 184, 0.15); border: 1px solid #64748B; border-radius: 8px; padding: 10px 14px; margin: 8px 0; color: #94A3B8;">
                    ⚪ Camera stream stopped. Hardware resource released safely.
                </div>
                """, unsafe_allow_html=True)
