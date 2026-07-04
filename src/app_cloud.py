"""
EdgeGesture-HCI — Cloud Deployment Version
Uses streamlit-webrtc for browser-based webcam streaming.
Works on Hugging Face Spaces with TURN server relay.
"""

import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, WebRtcMode
import av
import cv2
import numpy as np
import os
import sys
import threading

# ─── Path Setup ───────────────────────────────────────────────
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SRC_DIR)
sys.path.insert(0, SRC_DIR)
sys.path.insert(0, BASE_DIR)

from config import GESTURE_LABELS, GESTURE_TO_COMMAND, MEDIAPIPE_CONFIG
from hand_tracker import HandTracker
from gesture_classifier import GestureClassifier

# ─── Page Config ──────────────────────────────────────────────
st.set_page_config(
    page_title="EdgeGesture-HCI | Space Mission Gesture Control",
    page_icon="🚀",
    layout="wide",
)

# ─── Load Model (cached) ─────────────────────────────────────
@st.cache_resource
def load_classifier():
    model_path = os.path.join(BASE_DIR, "models", "gesture_model_robust.h5")
    encoder_path = os.path.join(BASE_DIR, "models", "label_encoder.pkl")
    return GestureClassifier(model_path=model_path, encoder_path=encoder_path)

classifier = load_classifier()


# ─── WebRTC Video Processor ──────────────────────────────────
class GestureProcessor(VideoProcessorBase):
    """Processes each video frame: detect hand -> classify gesture -> draw overlay."""

    def __init__(self):
        self.tracker = HandTracker(
            max_hands=MEDIAPIPE_CONFIG["max_num_hands"],
            detection_conf=MEDIAPIPE_CONFIG["min_detection_confidence"],
            tracking_conf=MEDIAPIPE_CONFIG["min_tracking_confidence"],
        )
        self.gesture = "background"
        self.command = "NO COMMAND (idle)"
        self.confidence = 0.0
        self.finger_states = None
        self.lock = threading.Lock()

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        """Process a single video frame from the browser webcam."""
        img = frame.to_ndarray(format="bgr24")
        img = cv2.flip(img, 1)

        # Step 1: Detect hand landmarks
        results = self.tracker.process_frame(img)
        landmarks = self.tracker.get_landmark_array(results)

        # Step 2: Classify gesture
        classifier.update(landmarks)
        gesture = classifier.classify(landmarks)
        command = GESTURE_TO_COMMAND.get(gesture, "UNKNOWN")

        # Step 3: Get confidence
        confidence = 0.0
        if classifier.use_model and landmarks is not None:
            flat = landmarks.flatten().reshape(1, -1)
            pred = classifier.model.predict(flat, verbose=0)
            confidence = float(np.max(pred[0])) * 100

        # Step 4: Get finger states
        finger_states = None
        if landmarks is not None:
            finger_states = self.tracker.get_finger_states(landmarks)

        # Thread-safe update of shared state
        with self.lock:
            self.gesture = gesture
            self.command = command
            self.confidence = confidence
            self.finger_states = finger_states

        # Step 5: Draw landmarks on frame
        img = self.tracker.draw_landmarks(img, results)

        # Step 6: Draw text overlay
        color = (0, 255, 170) if gesture != "background" else (150, 150, 150)
        cv2.putText(img, f"Gesture: {gesture}", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
        cv2.putText(img, f"Command: {command}", (10, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (245, 200, 66), 2)
        cv2.putText(img, f"Confidence: {confidence:.1f}%", (10, 115),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        return av.VideoFrame.from_ndarray(img, format="bgr24")


# ─── TURN/STUN Configuration ─────────────────────────────────
def get_ice_servers():
    """Build ICE servers list. Uses TURN credentials from environment if available."""
    ice_servers = [
        {"urls": ["stun:stun.l.google.com:19302"]},
        {"urls": ["stun:stun1.l.google.com:19302"]},
        {"urls": ["stun:stun2.l.google.com:19302"]},
    ]

    # Check for TURN server credentials in HF Space Secrets
    turn_url = os.environ.get("TURN_URL")
    turn_username = os.environ.get("TURN_USERNAME")
    turn_credential = os.environ.get("TURN_CREDENTIAL")

    if turn_url and turn_username and turn_credential:
        ice_servers.append({
            "urls": [turn_url],
            "username": turn_username,
            "credential": turn_credential,
        })
        # Also add TCP variant for restrictive firewalls
        if "?" not in turn_url:
            ice_servers.append({
                "urls": [turn_url + "?transport=tcp"],
                "username": turn_username,
                "credential": turn_credential,
            })

    return ice_servers


# ─── Title (native Streamlit) ────────────────────────────────
st.title("🚀 EdgeGesture-HCI")
st.caption("Real-Time Contactless Gesture Control for Space Missions | ISRO x MANIT Bhopal")

# ─── Sidebar ──────────────────────────────────────────────────
with st.sidebar:
    st.header("Gesture Commands")
    for gesture, command in GESTURE_TO_COMMAND.items():
        if gesture != "background":
            st.text(f"  {gesture:12s} -> {command}")

    st.divider()
    st.caption(f"Model: CNN-GRU | Accuracy: 91.72%")
    st.caption(f"Mode: {'Deep Learning' if classifier.use_model else 'Rule-based'}")
    st.caption("MediaPipe: Tasks API v0.10+")

# ─── Main Layout ──────────────────────────────────────────────
col_cam, col_info = st.columns([2, 1])

with col_cam:
    st.subheader("Live Camera Feed")
    st.caption("Allow camera access when prompted by your browser.")

    RTC_CONFIGURATION = {"iceServers": get_ice_servers()}

    ctx = webrtc_streamer(
        key="gesture-recognition",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=RTC_CONFIGURATION,
        video_processor_factory=GestureProcessor,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )

with col_info:
    st.subheader("Detection")
    gesture_placeholder = st.empty()
    command_placeholder = st.empty()
    finger_placeholder = st.empty()
    confidence_placeholder = st.empty()

# ─── Live Info Updates ────────────────────────────────────────
if ctx.video_processor:
    import time

    while ctx.state.playing:
        with ctx.video_processor.lock:
            gesture = ctx.video_processor.gesture
            command = ctx.video_processor.command
            confidence = ctx.video_processor.confidence
            finger_states = ctx.video_processor.finger_states

        with col_info:
            if gesture != "background":
                gesture_placeholder.success(f"**{gesture.upper()}** -> {command}")
            else:
                gesture_placeholder.info("IDLE - No gesture detected")

            confidence_placeholder.metric("Confidence", f"{confidence:.1f}%")

            if finger_states:
                fingers = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
                finger_text = " | ".join(
                    f"{fingers[i]}: {'UP' if finger_states[i] else 'DN'}"
                    for i in range(5)
                )
                finger_placeholder.caption(f"Fingers: {finger_text}")

        time.sleep(0.1)

# ─── Info Section ─────────────────────────────────────────────
st.divider()

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Model")
    st.write("CNN-GRU Hybrid Architecture")
    st.write("91.72% Test Accuracy")
    st.write("11 Gesture Classes | ~4MB Model")

with col2:
    st.subheader("Robustness")
    st.write("Trained with 12x augmentation:")
    st.write("Microgravity jitter, Scale variation, Fingertip occlusion")

with col3:
    st.subheader("Space Mission Ready")
    st.write("Designed for ISRO missions:")
    st.write("Contactless control, Edge-deployable, Real-time at 30 FPS")

st.divider()
st.caption("Built at MANIT Bhopal | ISRO-affiliated research project | CNN-GRU + MediaPipe")
