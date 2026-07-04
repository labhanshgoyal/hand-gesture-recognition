"""
EdgeGesture-HCI — Cloud Deployment Version
Uses Streamlit's built-in camera_input for universal webcam support.
No WebRTC/TURN/STUN needed — works everywhere.
"""

import streamlit as st
import cv2
import numpy as np
import os
import sys
from PIL import Image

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

# ─── Load Resources (cached) ─────────────────────────────────
@st.cache_resource
def load_classifier():
    model_path = os.path.join(BASE_DIR, "models", "gesture_model_robust.h5")
    encoder_path = os.path.join(BASE_DIR, "models", "label_encoder.pkl")
    return GestureClassifier(model_path=model_path, encoder_path=encoder_path)

@st.cache_resource
def load_tracker():
    return HandTracker(
        max_hands=MEDIAPIPE_CONFIG["max_num_hands"],
        detection_conf=MEDIAPIPE_CONFIG["min_detection_confidence"],
        tracking_conf=MEDIAPIPE_CONFIG["min_tracking_confidence"],
    )

classifier = load_classifier()
tracker = load_tracker()

# ─── Title ────────────────────────────────────────────────────
st.title("🚀 EdgeGesture-HCI")
st.caption("Real-Time Contactless Gesture Control for Space Missions | ISRO x MANIT Bhopal")

# ─── Sidebar ──────────────────────────────────────────────────
with st.sidebar:
    st.header("📋 Gesture Commands")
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
    st.subheader("📷 Camera Input")
    st.caption("Take a photo showing your hand gesture. The model will classify it instantly.")

    # Built-in Streamlit camera — works on ALL platforms, no WebRTC needed
    camera_photo = st.camera_input("Show your gesture to the camera")

with col_info:
    st.subheader("🎯 Detection Result")

    if camera_photo is not None:
        # Convert captured photo to OpenCV format
        img_pil = Image.open(camera_photo)
        img_array = np.array(img_pil)
        img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        img_bgr = cv2.flip(img_bgr, 1)  # Mirror

        # Step 1: Detect hand landmarks
        results = tracker.process_frame(img_bgr)
        landmarks = tracker.get_landmark_array(results)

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

        # Step 4: Draw landmarks on frame
        img_bgr = tracker.draw_landmarks(img_bgr, results)

        # Draw text overlay
        color = (0, 255, 170) if gesture != "background" else (150, 150, 150)
        cv2.putText(img_bgr, f"Gesture: {gesture}", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
        cv2.putText(img_bgr, f"Command: {command}", (10, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (245, 200, 66), 2)
        cv2.putText(img_bgr, f"Confidence: {confidence:.1f}%", (10, 115),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        # Show processed image
        img_result = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        # ─── Display Results ──────────────────────────
        if gesture != "background":
            st.success(f"**Gesture: {gesture.upper()}**")
            st.info(f"**Command: {command}**")
        else:
            st.warning("No gesture detected — show your hand clearly")

        st.metric("Confidence", f"{confidence:.1f}%")

        # Show finger states
        if landmarks is not None:
            finger_states = tracker.get_finger_states(landmarks)
            if finger_states:
                fingers = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
                finger_text = " | ".join(
                    f"{fingers[i]}: {'UP' if finger_states[i] else 'DN'}"
                    for i in range(5)
                )
                st.caption(f"Fingers: {finger_text}")
    else:
        st.info("Click the camera button to capture a gesture")

# ─── Show processed image with landmarks ─────────────────────
if camera_photo is not None:
    st.subheader("🖐️ Processed Frame with Landmarks")
    st.image(img_result, caption=f"Detected: {gesture} | Command: {command}", use_container_width=True)

# ─── Info Section ─────────────────────────────────────────────
st.divider()

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("🧠 Model")
    st.write("CNN-GRU Hybrid Architecture")
    st.write("91.72% Test Accuracy")
    st.write("11 Gesture Classes | ~4MB Model")

with col2:
    st.subheader("🛡️ Robustness")
    st.write("Trained with 12x augmentation:")
    st.write("Microgravity jitter, Scale variation, Fingertip occlusion")

with col3:
    st.subheader("🚀 Space Mission Ready")
    st.write("Designed for ISRO missions:")
    st.write("Contactless control, Edge-deployable, Real-time at 30 FPS")

st.divider()
st.caption("Built at MANIT Bhopal | ISRO-affiliated research project | CNN-GRU + MediaPipe")
