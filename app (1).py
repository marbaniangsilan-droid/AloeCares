# ============================================================
# ALOECARE WEBSITE
# Aloe Vera Verification, Classification & Detection
# Render deployment version
# ============================================================

import os
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image
from ultralytics import YOLO

# Put the model files in the same folder as this app.py.
BASE_DIR = Path(__file__).resolve().parent

VERIFY_PATH = BASE_DIR / "aloe_verification_best.pt"
CLASSIFY_PATH = BASE_DIR / "classify_best.pt"
DETECT_PATH = BASE_DIR / "detect_best.pt"

# Load models when the service starts.
required_models = {
    "verification": VERIFY_PATH,
    "classification": CLASSIFY_PATH,
    "detection": DETECT_PATH,
}
missing = [f"{name}: {path.name}" for name, path in required_models.items() if not path.is_file()]
if missing:
    raise FileNotFoundError(
        "Missing model file(s): " + ", ".join(missing) +
        ". Upload all three .pt files alongside app.py."
    )

print("Loading AloeCare models...")
verification_model = YOLO(str(VERIFY_PATH))
classification_model = YOLO(str(CLASSIFY_PATH))
detection_model = YOLO(str(DETECT_PATH))
print("All three AloeCare models loaded.")


def verify_aloe_image(image):
    if image is None:
        return False, "Please upload an image first."

    try:
        result = verification_model.predict(
            source=image, imgsz=224, verbose=False
        )[0]

        if result.probs is None:
            return False, "Unable to verify this image."

        probabilities = result.probs.data.cpu().numpy()
        predicted_index = int(np.argmax(probabilities))
        predicted_class = verification_model.names[predicted_index]
        confidence = float(probabilities[predicted_index])

        if isinstance(predicted_class, str):
            predicted_class = predicted_class.replace(" ", "_")

        if predicted_class == "Aloe_Vera" and confidence >= 0.80:
            return True, (
                f"Aloe vera image verified successfully "
                f"({confidence * 100:.2f}%)."
            )

        return False, "Image rejected! Please upload an Aloe vera leaf image."

    except Exception as exc:
        return False, f"Verification error: {exc}"


def classify_leaf(image):
    if image is None:
        return "Please upload an image first."

    is_aloe, message = verify_aloe_image(image)
    if not is_aloe:
        return message

    try:
        result = classification_model.predict(
            source=image, imgsz=224, verbose=False
        )[0]

        if result.probs is None:
            return "Classification model did not return class probabilities."

        probabilities = result.probs.data.cpu().numpy()
        class_names = classification_model.names
        top_index = int(np.argmax(probabilities))
        disease_name = class_names[top_index]
        confidence = float(probabilities[top_index]) * 100

        output = (
            "ALOECARE CLASSIFICATION RESULT\n"
            "================================\n\n"
            "Verification: Aloe vera accepted\n"
            f"Disease: {disease_name}\n"
            f"Confidence: {confidence:.2f}%\n\n"
            "TOP 3 PREDICTIONS\n"
            "----------------------------\n"
        )

        top_indices = np.argsort(probabilities)[::-1][:3]
        for index in top_indices:
            name = class_names[int(index)]
            score = float(probabilities[index]) * 100
            output += f"{name}: {score:.2f}%\n"

        return output

    except Exception as exc:
        return f"Classification error: {exc}"


def detect_leaf(image):
    if image is None:
        return None, "Please upload an image first."

    is_aloe, message = verify_aloe_image(image)
    if not is_aloe:
        return None, message

    try:
        result = detection_model.predict(
            source=image, imgsz=960, conf=0.25, verbose=False
        )[0]

        annotated = result.plot()
        annotated_image = Image.fromarray(annotated[:, :, ::-1].copy())

        if result.boxes is None or len(result.boxes) == 0:
            return annotated_image, "No disease detected. The leaf may be healthy."

        class_names = detection_model.names
        output = (
            "ALOECARE DISEASE DETECTION RESULT\n"
            "================================\n\n"
        )

        detected_count = 0
        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0]) * 100
            disease_name = class_names[class_id]
            detected_count += 1
            output += (
                f"{detected_count}. {disease_name} - "
                f"{confidence:.2f}% confidence\n"
            )

        output += f"\nTotal detections: {detected_count}"
        return annotated_image, output

    except Exception as exc:
        return None, f"Detection error: {exc}"


custom_css = """
.gradio-container {
    background: #f8fbf6 !important;
    color: #111111 !important;
    max-width: 1200px !important;
}
.gradio-container, .gradio-container p, .gradio-container label,
.gradio-container h1, .gradio-container h2, .gradio-container h3 {
    color: #111111 !important;
}
button {
    background: #dcebd8 !important;
    color: #111111 !important;
    border: 1px solid #b8d2b1 !important;
    border-radius: 10px !important;
}
button:hover { background: #cfe3c8 !important; }
input, textarea {
    background: #ffffff !important;
    color: #111111 !important;
    border: 1px solid #cbd8c7 !important;
    border-radius: 8px !important;
}
.welcome-title {
    text-align: center;
    font-size: 38px;
    font-weight: bold;
    color: #111111 !important;
    padding: 25px 10px;
}
footer, .built-with, .api-info, .api-docs,
a[href*="/api"], a[href*="api_info"] {
    display: none !important;
}
button[aria-label="Settings"], button[title="Settings"],
.settings, #settings { display: none !important; }
"""


def open_classification():
    return (
        gr.update(visible=False),
        gr.update(visible=True),
        gr.update(visible=False),
    )


def open_detection():
    return (
        gr.update(visible=False),
        gr.update(visible=False),
        gr.update(visible=True),
    )


def back_to_welcome():
    return (
        gr.update(visible=True),
        gr.update(visible=False),
        gr.update(visible=False),
    )


with gr.Blocks(
    title="AloeCare",
    theme=gr.themes.Soft(
        primary_hue="green",
        secondary_hue="green",
        neutral_hue="slate",
    ),
    css=custom_css,
) as demo:

    with gr.Column(visible=True) as welcome_page:
        gr.HTML('<div class="welcome-title">Welcome AloeCare</div>')
        with gr.Row():
            classification_open = gr.Button(
                "Classification", variant="primary", size="lg"
            )
            detection_open = gr.Button(
                "Detection", variant="primary", size="lg"
            )

    with gr.Column(visible=False) as classification_page:
        classify_image = gr.Image(
            label="Upload Image", type="pil", sources=["upload"]
        )
        classify_button = gr.Button("Classify", variant="primary")
        classify_output = gr.Textbox(
            label="Classification Result", lines=10, interactive=False
        )
        back_classification = gr.Button("Back")
        classify_button.click(
            fn=classify_leaf,
            inputs=classify_image,
            outputs=classify_output,
        )

    with gr.Column(visible=False) as detection_page:
        detect_image = gr.Image(
            label="Upload Image", type="pil", sources=["upload"]
        )
        detect_button = gr.Button("Detect", variant="primary")
        detect_output_image = gr.Image(
            label="Detection Result", interactive=False
        )
        detect_output_text = gr.Textbox(
            label="Detection Details", lines=8, interactive=False
        )
        back_detection = gr.Button("Back")
        detect_button.click(
            fn=detect_leaf,
            inputs=detect_image,
            outputs=[detect_output_image, detect_output_text],
        )

    classification_open.click(
        fn=open_classification,
        outputs=[welcome_page, classification_page, detection_page],
    )
    detection_open.click(
        fn=open_detection,
        outputs=[welcome_page, classification_page, detection_page],
    )
    back_classification.click(
        fn=back_to_welcome,
        outputs=[welcome_page, classification_page, detection_page],
    )
    back_detection.click(
        fn=back_to_welcome,
        outputs=[welcome_page, classification_page, detection_page],
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "10000"))
    demo.launch(server_name="0.0.0.0", server_port=port)
