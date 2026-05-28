
import os
import json
import time
import math
import warnings
import collections
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

warnings.filterwarnings("ignore")

import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import onnxruntime as ort
import plotly.graph_objects as go

st.set_page_config(
    page_title="GestureAI",
    page_icon="🖐",
    layout="wide",
)

st.markdown("""
<style>

.main {
    background-color: #0e1117;
}

.kpi-grid {
    display:flex;
    gap:1rem;
    margin-bottom:1rem;
}

.kpi-card {
    flex:1;
    background:#1c2333;
    padding:1rem;
    border-radius:12px;
    text-align:center;
}

.kpi-value {
    font-size:2rem;
    font-weight:700;
    color:#4fffb0;
}

.kpi-label {
    color:#9ba3af;
    font-size:0.8rem;
}

.pred-banner {
    background:#1c2333;
    padding:1rem;
    border-radius:12px;
    text-align:center;
    margin-bottom:1rem;
}

.pred-gesture {
    font-size:2rem;
    color:white;
    font-weight:700;
}

.pred-conf {
    color:#4fffb0;
}

</style>
""", unsafe_allow_html=True)

MODEL_DIR = Path("gesture_model")

ONNX_PATH = MODEL_DIR / "gesture_model.onnx"
META_PATH = MODEL_DIR / "metadata.json"
TASK_PATH = MODEL_DIR / "hand_landmarker.task"

GESTURE_EMOJI = {
    "palm": "🖐",
    "l": "👆",
    "fist": "✊",
    "thumb": "👍",
    "index": "☝️",
    "ok": "👌",
    "palm_moved": "🤚",
    "c": "🤙",
    "down": "👇",
}


def normalize_landmarks(coords: np.ndarray):

    origin = coords[0].copy()
    coords = coords - origin

    scale = np.linalg.norm(coords, axis=1).max() + 1e-8
    coords = coords / scale

    ref_vec = coords[9, :2]

    angle = math.atan2(ref_vec[0], ref_vec[1])

    ca = math.cos(angle)
    sa = math.sin(angle)

    rot = np.array([
        [ca, -sa],
        [sa,  ca]
    ], dtype=np.float32)

    coords[:, :2] = coords[:, :2] @ rot.T

    return coords.flatten().astype(np.float32)


@st.cache_resource
def load_model():

    if not ONNX_PATH.exists():
        st.error(f"ONNX model not found:\n{ONNX_PATH}")
        st.stop()

    opts = ort.SessionOptions()

    opts.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )

    session = ort.InferenceSession(
        str(ONNX_PATH),
        sess_options=opts,
        providers=["CPUExecutionProvider"]
    )

    with open(META_PATH, "r") as f:
        meta = json.load(f)

    return session, meta


@st.cache_resource
def load_hand_detector(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
):

    if not TASK_PATH.exists():
        st.error(f"hand_landmarker.task not found:\n{TASK_PATH}")
        st.stop()

    base_options = python.BaseOptions(
        model_asset_path=str(TASK_PATH)
    )

    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=1,
        min_hand_detection_confidence=min_detection_confidence,
        min_tracking_confidence=min_tracking_confidence,
        min_hand_presence_confidence=0.5,
        running_mode=vision.RunningMode.IMAGE,
    )

    detector = vision.HandLandmarker.create_from_options(options)

    return detector


def run_inference(session, feat):

    input_name = session.get_inputs()[0].name

    logits = session.run(
        None,
        {input_name: feat[np.newaxis]}
    )[0][0]

    exp = np.exp(logits - logits.max())

    probs = exp / exp.sum()

    return probs


def process_frame(
    frame_bgr,
    detector,
    session,
    meta,
    draw_landmarks=True,
    draw_bbox=True,
):

    h, w = frame_bgr.shape[:2]

    frame_rgb = cv2.cvtColor(
        frame_bgr,
        cv2.COLOR_BGR2RGB
    )

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=np.ascontiguousarray(frame_rgb),
    )

    detection_result = detector.detect(mp_image)

    pred_info = None

    if detection_result.hand_landmarks:

        hand_lm = detection_result.hand_landmarks[0]

        coords = np.array(
            [[p.x, p.y, p.z] for p in hand_lm],
            dtype=np.float32
        )

        feat = normalize_landmarks(coords)

        probs = run_inference(session, feat)

        top3_idx = np.argsort(probs)[::-1][:3]

        idx_to_lbl = meta["idx_to_label"]

        top3_labels = [
            idx_to_lbl[str(i)]
            for i in top3_idx
        ]

        top3_probs = probs[top3_idx].tolist()

        pred_info = {
            "label": top3_labels[0],
            "confidence": top3_probs[0],
            "top3_labels": top3_labels,
            "top3_probs": top3_probs,
        }


        if draw_landmarks:

            connections = vision.HandLandmarksConnections.HAND_CONNECTIONS

            for connection in connections:

                start_idx = connection.start
                end_idx = connection.end

                x0 = int(hand_lm[start_idx].x * w)
                y0 = int(hand_lm[start_idx].y * h)

                x1 = int(hand_lm[end_idx].x * w)
                y1 = int(hand_lm[end_idx].y * h)

                cv2.line(
                    frame_bgr,
                    (x0, y0),
                    (x1, y1),
                    (0, 255, 0),
                    2,
                )

            for lm in hand_lm:

                cx = int(lm.x * w)
                cy = int(lm.y * h)

                cv2.circle(
                    frame_bgr,
                    (cx, cy),
                    4,
                    (255, 0, 0),
                    -1,
                )


        if draw_bbox:

            xs = [p.x * w for p in hand_lm]
            ys = [p.y * h for p in hand_lm]

            x1 = int(min(xs)) - 15
            y1 = int(min(ys)) - 15

            x2 = int(max(xs)) + 15
            y2 = int(max(ys)) + 15

            x1 = max(0, x1)
            y1 = max(0, y1)

            x2 = min(w, x2)
            y2 = min(h, y2)

            cv2.rectangle(
                frame_bgr,
                (x1, y1),
                (x2, y2),
                (79, 255, 176),
                2,
            )

            label = pred_info["label"]

            conf = pred_info["confidence"] * 100

            label_text = (
                f"{GESTURE_EMOJI.get(label, '')} "
                f"{label.upper()} "
                f"{conf:.0f}%"
            )

            cv2.putText(
                frame_bgr,
                label_text,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (79, 255, 176),
                2,
                cv2.LINE_AA,
            )

    return frame_bgr, pred_info

def make_confidence_chart(labels, probs):

    fig = go.Figure(go.Bar(
        x=probs,
        y=labels,
        orientation="h",
        text=[f"{p*100:.1f}%" for p in probs],
        textposition="inside",
    ))

    fig.update_layout(
        height=220,
        template="plotly_dark",
    )

    return fig


class FPSTracker:

    def __init__(self, window=30):
        self.times = collections.deque(maxlen=window)

    def tick(self):
        self.times.append(time.perf_counter())

    @property
    def fps(self):

        if len(self.times) < 2:
            return 0

        span = self.times[-1] - self.times[0]

        if span <= 0:
            return 0

        return (len(self.times) - 1) / span

def render_sidebar(meta):

    with st.sidebar:

        st.title("⚙️ Settings")

        det_conf = st.slider(
            "Detection Confidence",
            0.1,
            1.0,
            0.5,
            0.05,
        )

        trk_conf = st.slider(
            "Tracking Confidence",
            0.1,
            1.0,
            0.5,
            0.05,
        )

        draw_landmarks = st.checkbox(
            "Draw Landmarks",
            value=True,
        )

        draw_bbox = st.checkbox(
            "Draw Bounding Box",
            value=True,
        )

        flip_camera = st.checkbox(
            "Mirror Camera",
            value=True,
        )

        st.markdown("---")

        st.subheader("Gesture Classes")

        for idx, lbl in sorted(
            meta["idx_to_label"].items(),
            key=lambda x: int(x[0])
        ):

            emoji = GESTURE_EMOJI.get(lbl, "✋")

            st.markdown(
                f"{emoji} **{lbl}**"
            )

    return (
        det_conf,
        trk_conf,
        draw_landmarks,
        draw_bbox,
        flip_camera,
    )

def main():

    st.title("🖐 GestureAI")

    st.caption(
        "Real-Time Cross-Domain Hand Gesture Recognition"
    )

    session, meta = load_model()

    (
        det_conf,
        trk_conf,
        draw_landmarks,
        draw_bbox,
        flip_camera,
    ) = render_sidebar(meta)

    detector = load_hand_detector(
        det_conf,
        trk_conf,
    )

    col1, col2 = st.columns([3, 2])

    with col1:

        start_btn = st.button(
            "▶ Start Camera",
            width="stretch"
        )

        stop_btn = st.button(
            "⏹ Stop Camera",
            use_container_width=True,
        )

        frame_placeholder = st.empty()

    with col2:

        kpi_placeholder = st.empty()

        pred_placeholder = st.empty()

        chart_placeholder = st.empty()

    if "running" not in st.session_state:
        st.session_state.running = False

    if start_btn:
        st.session_state.running = True

    if stop_btn:
        st.session_state.running = False

    if st.session_state.running:

        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            st.error("Cannot open webcam")
            return

        fps_tracker = FPSTracker()

        frame_count = 0

        while st.session_state.running:

            start_time = time.perf_counter()

            ret, frame = cap.read()

            if not ret:
                st.error("Failed to read webcam")
                break

            if flip_camera:
                frame = cv2.flip(frame, 1)

            annotated, pred = process_frame(
                frame,
                detector,
                session,
                meta,
                draw_landmarks,
                draw_bbox,
            )

            fps_tracker.tick()

            fps = fps_tracker.fps

            latency = (
                time.perf_counter() - start_time
            ) * 1000

            frame_rgb = cv2.cvtColor(
                annotated,
                cv2.COLOR_BGR2RGB
            )

            frame_placeholder.image(frame_rgb, channels="RGB", width="stretch")


            kpi_html = f"""
            <div class='kpi-grid'>

                <div class='kpi-card'>
                    <div class='kpi-value'>{fps:.1f}</div>
                    <div class='kpi-label'>FPS</div>
                </div>

                <div class='kpi-card'>
                    <div class='kpi-value'>{latency:.1f}</div>
                    <div class='kpi-label'>Latency</div>
                </div>

                <div class='kpi-card'>
                    <div class='kpi-value'>{frame_count}</div>
                    <div class='kpi-label'>Frames</div>
                </div>

            </div>
            """

            kpi_placeholder.markdown(
                kpi_html,
                unsafe_allow_html=True,
            )


            if pred:

                label = pred["label"]

                conf = pred["confidence"] * 100

                emoji = GESTURE_EMOJI.get(label, "✋")

                pred_html = f"""
                <div class='pred-banner'>
                    <div class='pred-gesture'>
                        {emoji} {label.upper()}
                    </div>

                    <div class='pred-conf'>
                        Confidence: {conf:.1f}%
                    </div>
                </div>
                """

                pred_placeholder.markdown(
                    pred_html,
                    unsafe_allow_html=True,
                )

                labels = [
                    f"{GESTURE_EMOJI.get(l,'')} {l}"
                    for l in pred["top3_labels"]
                ]

                fig = make_confidence_chart(
                    labels,
                    pred["top3_probs"]
                )

                chart_placeholder.plotly_chart(
                    fig,
                    width="stretch",
                    config={"displayModeBar": False},
                    key=f"plotly_chart_{frame_count}"
                )

            frame_count += 1

        cap.release()

    else:

        frame_placeholder.markdown(
            """
            <div style="
                height:400px;
                display:flex;
                align-items:center;
                justify-content:center;
                background:#1c2333;
                border-radius:12px;
                color:#9ba3af;
                font-size:24px;
            ">
                🎥 Click Start Camera
            </div>
            """,
            unsafe_allow_html=True,
        )

if __name__ == "__main__":
    main()