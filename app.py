"""
Gradio app: upload a fundus image and get
  - the predicted DR grade,
  - a Grad-CAM picture showing where the model looked,
  - an uncertainty score from Monte Carlo Dropout, with a "review" flag,
  - a chat advisor that explains the result using the clinical guidelines (RAG).

The model is the ResNet-50 trained by train.py (python train.py).
Run python test_uncertainty.py once, so the review flag has a threshold.
Run python ingest.py once, so the guideline vector store exists.
Set API_KEY in .env for the advisor's LLM.

Preprocessing uses preprocessing.py's preprocess_image, the same function
used for training. Set USE_BEN_GRAHAM to match how the model was trained.
"""

import json
import os
import uuid

import numpy as np
import torch
import cv2
import gradio as gr

from model import build_model
from dataset import get_eval_transforms, IMAGENET_MEAN, IMAGENET_STD
from preprocessing import preprocess_image
from grad_cam import GradCAM
from uncertainty import predict_many_times, summarize
from rag_chain import build_conversational_chain

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CHECKPOINT_PATH = "best_model_stage2_dropout.pt"   # created by train.py
DROPOUT_P = 0.3                  # must match DROPOUT_P in train.py
NUM_PASSES = 30                  # how many times each image is shown to the model
THRESHOLD_FILE = "uncertainty_thresholds.json"   # created by test_uncertainty.py
USE_BEN_GRAHAM = False           # True only if you trained with --ben_graham

GRADE_NAMES = {
    0: "No DR",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
    4: "Proliferative DR",
}


def load_model():
    model = build_model(num_classes=5, pretrained=False, dropout_p=DROPOUT_P)
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
    model.to(device)
    model.eval()
    return model


def load_review_threshold():
    """Uncertainty value above which an image is flagged (None if not calculated yet)."""
    if not os.path.exists(THRESHOLD_FILE):
        return None
    with open(THRESHOLD_FILE) as f:
        return json.load(f).get("resnet50")


def denormalize(image_tensor):
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)
    image = image_tensor.detach().cpu().permute(1, 2, 0).numpy()
    return np.clip(image * std + mean, 0, 1)


def make_gradcam_overlay(image_tensor, cam):
    image = denormalize(image_tensor[0])
    image_uint8 = (image * 255).astype(np.uint8)
    heatmap = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(image_uint8, 0.55, heatmap, 0.45, 0)


# ---- Load once at startup, not for every upload ----
model = load_model()
transform = get_eval_transforms()
explainer = GradCAM(model, model.layer4[-1])
review_threshold = load_review_threshold()
advisor_chain = build_conversational_chain()


def predict(image_path):
    if image_path is None:
        return None, "Please upload a fundus image.", None, None, []

    image = preprocess_image(image_path, size=224, use_ben_graham=USE_BEN_GRAHAM)
    if image is None:
        return None, "Image failed quality checks (unreadable or too low quality).", None, None, []

    image_tensor = transform(image).unsqueeze(0).to(device)

    # 1) Show the image to the model many times with dropout ON
    result = summarize(predict_many_times(model, image_tensor, NUM_PASSES))
    predicted_class = int(result["predicted"][0])
    confidence = float(result["confidence"][0])
    uncertainty = float(result["uncertainty"][0])

    # 2) Grad-CAM for the predicted grade (dropout is OFF again here)
    cam, _ = explainer(image_tensor, class_index=predicted_class)
    overlay = make_gradcam_overlay(image_tensor, cam)

    # 3) Flag the image if the model is unusually unsure
    if review_threshold is None:
        flag = "not available yet (run test_uncertainty.py first)"
        uncertainty_status = "UNKNOWN"
    elif uncertainty >= review_threshold:
        flag = "HIGH UNCERTAINTY - please have this image checked by a doctor"
        uncertainty_status = "HIGH"
    else:
        flag = "none"
        uncertainty_status = "LOW"

    summary = (
        f"Predicted grade: {predicted_class} - {GRADE_NAMES[predicted_class]}\n"
        f"Confidence: {confidence:.1%}\n"
        f"Uncertainty score: {uncertainty:.3f}  (0 = very sure, 1 = just guessing)\n"
        f"Spread between passes: {float(result['spread'][0]):.3f}\n"
        f"Review flag: {flag}"
    )

    class_probs = {f"{i} - {GRADE_NAMES[i]}": float(result["mean_probs"][0][i]) for i in range(5)}

    advisor_context = {
        "session_id": str(uuid.uuid4()),
        "grade": predicted_class,
        "grade_name": GRADE_NAMES[predicted_class],
        "confidence": f"{confidence:.1%}",
        "uncertainty_status": uncertainty_status,
    }
    return overlay, summary, class_probs, advisor_context, []


def advise(message, history, advisor_context):
    if not advisor_context:
        return "Please upload a fundus image and click Analyze first."
    response = advisor_chain.invoke(
        {
            "input": message,
            "grade": advisor_context["grade"],
            "grade_name": advisor_context["grade_name"],
            "confidence": advisor_context["confidence"],
            "uncertainty_status": advisor_context["uncertainty_status"],
        },
        config={"configurable": {"session_id": advisor_context["session_id"]}},
    )
    return response["answer"]


with gr.Blocks(title="Diabetic Retinopathy Grading") as demo:
    gr.Markdown(
        "# Diabetic Retinopathy Grading\n"
        "Upload a fundus image to get a DR severity grade (0-4), a Grad-CAM "
        "heatmap showing which regions drove the prediction, and an "
        "uncertainty score from Monte Carlo Dropout. Then ask the advisor "
        "about the result."
    )
    advisor_state = gr.State(None)

    with gr.Row():
        with gr.Column():
            image_input = gr.Image(type="filepath", label="Upload fundus image")
            analyze_button = gr.Button("Analyze", variant="primary")
        with gr.Column():
            cam_output = gr.Image(label="Grad-CAM explanation")
            summary_output = gr.Textbox(label="Prediction & uncertainty", lines=6)
            probs_output = gr.Label(label="Class probabilities", num_top_classes=5)

    gr.Markdown("## Ask the advisor")
    chatbot = gr.Chatbot(height=400, render=False)
    gr.ChatInterface(
        fn=advise,
        chatbot=chatbot,
        additional_inputs=[advisor_state],
        textbox=gr.Textbox(placeholder="Ask about this result...", render=False),
    )

    analyze_button.click(
        fn=predict,
        inputs=image_input,
        outputs=[cam_output, summary_output, probs_output, advisor_state, chatbot],
    )

if __name__ == "__main__":
    demo.launch()