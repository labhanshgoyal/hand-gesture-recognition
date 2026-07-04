"""
EdgeGesture-HCI — Cloud Deployment (Gradio)
Real-time webcam streaming with live gesture recognition.
Works natively on Hugging Face Spaces.
"""

import gradio as gr
import cv2
import numpy as np
import os
import sys

# ─── Path Setup ───────────────────────────────────────────────
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SRC_DIR)
sys.path.insert(0, SRC_DIR)
sys.path.insert(0, BASE_DIR)

from config import GESTURE_LABELS, GESTURE_TO_COMMAND, MEDIAPIPE_CONFIG
from hand_tracker import HandTracker
from gesture_classifier import GestureClassifier

# ─── Load Resources ──────────────────────────────────────────
model_path = os.path.join(BASE_DIR, "models", "gesture_model_robust.h5")
encoder_path = os.path.join(BASE_DIR, "models", "label_encoder.pkl")
classifier = GestureClassifier(model_path=model_path, encoder_path=encoder_path)
tracker = HandTracker(
    max_hands=MEDIAPIPE_CONFIG["max_num_hands"],
    detection_conf=MEDIAPIPE_CONFIG["min_detection_confidence"],
    tracking_conf=MEDIAPIPE_CONFIG["min_tracking_confidence"],
)

print("[OK] Model and tracker loaded successfully.")


# ─── Frame Processing ────────────────────────────────────────
def process_frame(frame):
    """Process a single webcam frame: detect hand -> classify -> annotate."""
    if frame is None:
        return None, "No input", "N/A", 0.0

    # Convert RGB (Gradio) to BGR (OpenCV)
    img_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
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

    # Step 5: Draw text overlay
    color = (0, 255, 170) if gesture != "background" else (150, 150, 150)
    cv2.putText(img_bgr, f"Gesture: {gesture}", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
    cv2.putText(img_bgr, f"Command: {command}", (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (245, 200, 66), 2)
    cv2.putText(img_bgr, f"Confidence: {confidence:.1f}%", (10, 115),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    # Convert back to RGB for Gradio output
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    return img_rgb, gesture.upper(), command, round(confidence, 1)


# ─── Gesture Command Table ───────────────────────────────────
gesture_table = "| Gesture | Command |\n|---|---|\n"
for g, c in GESTURE_TO_COMMAND.items():
    if g != "background":
        gesture_table += f"| {g} | {c} |\n"


# ─── Gradio Interface ────────────────────────────────────────
with gr.Blocks(
    title="EdgeGesture-HCI | Space Mission Gesture Control",
    theme=gr.themes.Soft(primary_hue="green", neutral_hue="slate"),
) as demo:

    gr.Markdown(
        """
        # 🚀 EdgeGesture-HCI
        ### Real-Time Contactless Gesture Control for Space Missions
        **ISRO x MANIT Bhopal** | CNN-GRU Model | 91.72% Accuracy | 11 Gesture Classes
        """
    )

    with gr.Row():
        # Left: Webcam input
        with gr.Column(scale=2):
            input_webcam = gr.Image(
                sources=["webcam"],
                streaming=True,
                label="Live Camera Feed",
                mirror_webcam=False,  # We handle mirroring in code
            )

        # Right: Results
        with gr.Column(scale=1):
            output_image = gr.Image(label="Processed Frame with Landmarks")
            gesture_output = gr.Textbox(label="Detected Gesture", lines=1)
            command_output = gr.Textbox(label="Spacecraft Command", lines=1)
            confidence_output = gr.Number(label="Confidence (%)", precision=1)

    # Wire up the streaming callback
    input_webcam.stream(
        fn=process_frame,
        inputs=[input_webcam],
        outputs=[output_image, gesture_output, command_output, confidence_output],
    )

    gr.Markdown("---")

    with gr.Row():
        with gr.Column():
            gr.Markdown(
                f"""
                ### 📋 Gesture Commands
                {gesture_table}
                """
            )
        with gr.Column():
            gr.Markdown(
                """
                ### 🧠 Model Details
                - **Architecture:** CNN-GRU Hybrid (3 Conv1D + 1 GRU)
                - **Test Accuracy:** 91.72%
                - **Classes:** 11 gesture types
                - **Model Size:** ~4MB
                - **Augmentation:** 12x (jitter, scale, occlusion)
                """
            )
        with gr.Column():
            gr.Markdown(
                """
                ### 🚀 About
                - Designed for ISRO space missions
                - Contactless spacecraft control
                - Edge-deployable on CPU hardware
                - MediaPipe 21-point hand landmarks
                - Adversarial robustness tested
                """
            )

    gr.Markdown(
        """
        ---
        *Built at MANIT Bhopal | ISRO-affiliated research project | [GitHub](https://github.com/labhanshgoyal/EdgeGesture-HCI)*
        """
    )


# ─── Launch ──────────────────────────────────────────────────
if __name__ == "__main__":
    demo.launch()
