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

Start it with:  python app.py   (or python main.py)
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


# =========================================================================
#  Look and feel (colours, banner, cards). Nothing below changes the model.
# =========================================================================

# colour of the grade badge: green (healthy) -> red (most severe)
GRADE_COLORS = {0: "#16a34a", 1: "#65a30d", 2: "#d97706", 3: "#ea580c", 4: "#dc2626"}

THEME = gr.themes.Soft(
    primary_hue="teal",
    secondary_hue="cyan",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
    radius_size=gr.themes.sizes.radius_lg,
).set(
    button_primary_background_fill="linear-gradient(90deg, #0d9488, #0891b2)",
    button_primary_background_fill_hover="linear-gradient(90deg, #0f766e, #0e7490)",
    button_primary_text_color="white",
)

CSS = """
.gradio-container { max-width: 1180px !important; margin: 0 auto !important; }

/* banner */
.dr-hero { display: flex; align-items: center; gap: 20px; padding: 26px 30px; border-radius: 20px;
           color: #fff; background: linear-gradient(120deg, #0f766e 0%, #0891b2 55%, #2563eb 100%);
           box-shadow: 0 12px 30px rgba(8, 145, 178, .28); }
.dr-hero svg { flex: none; background: rgba(255, 255, 255, .18); border-radius: 18px; padding: 12px; }
.dr-hero h1 { margin: 0; font-size: 1.75rem; font-weight: 700; color: #fff; line-height: 1.2; }
.dr-hero p { margin: 6px 0 0; font-size: 1rem; color: #fff; opacity: .93; }

/* three-step strip */
.dr-steps { display: flex; gap: 10px; flex-wrap: wrap; margin: 16px 0 4px; }
.dr-step { display: flex; align-items: center; gap: 9px; padding: 8px 15px; border-radius: 999px; font-size: .92rem;
           background: var(--background-fill-secondary); border: 1px solid var(--border-color-primary); }
.dr-step b { display: inline-flex; width: 22px; height: 22px; border-radius: 50%; align-items: center;
             justify-content: center; background: #0d9488; color: #fff; font-size: .8rem; }

/* cards */
.dr-card { border: 1px solid var(--border-color-primary); border-radius: 18px; padding: 22px;
           background: var(--background-fill-primary); box-shadow: 0 6px 22px rgba(15, 23, 42, .07); }
.dr-card h3 { margin: 0 0 4px; font-size: 1.05rem; }
.dr-muted { color: var(--body-text-color-subdued); font-size: .9rem; }

/* result card */
.dr-head { display: flex; align-items: center; gap: 18px; margin-bottom: 18px; }
.dr-badge { flex: none; width: 78px; height: 78px; border-radius: 50%; display: flex; align-items: center;
            justify-content: center; font-size: 2.3rem; font-weight: 800; color: #fff;
            box-shadow: 0 6px 16px rgba(0, 0, 0, .18); }
.dr-grade-name { font-size: 1.6rem; font-weight: 700; line-height: 1.15; }
.dr-metrics { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-bottom: 18px; }
.dr-metric { background: var(--background-fill-secondary); border-radius: 14px; padding: 12px 14px; }
.dr-metric-label { font-size: .78rem; text-transform: uppercase; letter-spacing: .04em;
                   color: var(--body-text-color-subdued); }
.dr-metric-value { font-size: 1.35rem; font-weight: 700; margin-top: 2px; }

/* uncertainty meter */
.dr-meter { position: relative; height: 12px; border-radius: 999px; margin-top: 8px;
            background: linear-gradient(90deg, #86efac 0%, #fde047 50%, #fca5a5 100%); }
.dr-meter-fill { position: absolute; top: -4px; width: 4px; height: 20px; border-radius: 3px; background: #0f172a;
                 box-shadow: 0 0 0 2px #fff; transform: translateX(-2px); }
.dr-meter-mark { position: absolute; top: -7px; height: 26px; border-left: 2px dashed #64748b; }
.dr-meter-scale { display: flex; justify-content: space-between; font-size: .78rem; margin-top: 8px;
                  color: var(--body-text-color-subdued); }

/* review banner */
.dr-flag { margin-top: 18px; padding: 13px 16px; border-radius: 14px; font-weight: 600; font-size: .95rem; }
.dr-flag-high { background: #fef2f2; color: #991b1b; border: 1px solid #fecaca; }
.dr-flag-ok { background: #f0fdf4; color: #166534; border: 1px solid #bbf7d0; }
.dr-flag-unknown { background: #f1f5f9; color: #334155; border: 1px solid #cbd5e1; }
.dr-warn { background: #fffbeb; color: #92400e; border: 1px solid #fde68a; border-radius: 14px; padding: 14px 16px; }

/* footer */
.dr-footer { text-align: center; font-size: .85rem; padding: 16px 8px 4px; color: var(--body-text-color-subdued); }

@media (max-width: 700px) {
  .dr-hero { flex-direction: column; align-items: flex-start; padding: 20px; }
  .dr-hero h1 { font-size: 1.4rem; }
  .dr-metrics { grid-template-columns: 1fr; }
}
"""

EYE_ICON = (
    '<svg width="64" height="64" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="1.7" '
    'stroke-linecap="round" stroke-linejoin="round"><path d="M2 12s3.6-7 10-7 10 7 10 7-3.6 7-10 7S2 12 2 12z"/>'
    '<circle cx="12" cy="12" r="3.2"/></svg>'
)

HERO_HTML = f"""
<div class="dr-hero">
  {EYE_ICON}
  <div>
    <h1>Diabetic Retinopathy Screening Assistant</h1>
    <p>Grade a retinal image, visualize using a heatmap, find out how sure it is,
       and get guideline-based advice.</p>
  </div>
</div>
<div class="dr-steps">
  <div class="dr-step"><b>1</b> Upload a fundus image</div>
  <div class="dr-step"><b>2</b> Click Analyze</div>
  <div class="dr-step"><b>3</b> Ask the advisor about the result</div>
</div>
"""

PLACEHOLDER_HTML = """
<div class="dr-card">
  <h3>Your result will appear here</h3>
  <p class="dr-muted">Upload a retinal (fundus) photograph on the left and click <b>Analyze</b>.
  You will see the predicted grade, how sure the AI is, and a heatmap of the areas it focused on.</p>
</div>
"""

FOOTER_HTML = """
<div class="dr-footer">
  This is an AI screening aid, not a diagnosis. It does not replace an eye examination:
  please always confirm the result with an ophthalmologist.<br>
  Advice is based on clinical guidelines (WHO, AAO, ICO and others).
</div>
"""

SUGGESTED_QUESTIONS = [
    "What does this result mean?",
    "What causes diabetic retinopathy?",
    "What treatments are available?",
    "How often should I get my eyes checked?",
]


def message_card(text):
    """A small warning card, used for errors such as a poor-quality image."""
    return f'<div class="dr-warn">{text}</div>'


def result_card(predicted_class, confidence, uncertainty, spread, threshold, status):
    """HTML for the result: grade badge, three numbers, uncertainty meter and review banner."""
    color = GRADE_COLORS[predicted_class]
    meter_position = max(0.0, min(1.0, uncertainty)) * 100
    threshold_mark = ""
    if threshold is not None:
        threshold_mark = (
            f'<div class="dr-meter-mark" style="left:{max(0.0, min(1.0, threshold)) * 100:.1f}%" '
            f'title="review threshold"></div>'
        )

    if status == "HIGH":
        flag_class = "high"
        flag_text = "High uncertainty: please have this image checked by an ophthalmologist."
    elif status == "LOW":
        flag_class = "ok"
        flag_text = "No review flag. This is still a screening result, so please confirm it with an eye doctor."
    else:
        flag_class = "unknown"
        flag_text = "Review flag not available yet (run test_uncertainty.py first)."

    return f"""
<div class="dr-card">
  <div class="dr-head">
    <div class="dr-badge" style="background:{color}">{predicted_class}</div>
    <div>
      <div class="dr-grade-name">{GRADE_NAMES[predicted_class]}</div>
      <div class="dr-muted">Predicted DR grade (scale 0 to 4)</div>
    </div>
  </div>
  <div class="dr-metrics">
    <div class="dr-metric"><div class="dr-metric-label">Confidence</div>
      <div class="dr-metric-value">{confidence:.1%}</div></div>
    <div class="dr-metric"><div class="dr-metric-label">Uncertainty</div>
      <div class="dr-metric-value">{uncertainty:.3f}</div></div>
    <div class="dr-metric"><div class="dr-metric-label">Spread</div>
      <div class="dr-metric-value">{spread:.3f}</div></div>
  </div>
  <div class="dr-muted">Uncertainty from Monte Carlo Dropout ({NUM_PASSES} passes)</div>
  <div class="dr-meter">{threshold_mark}<div class="dr-meter-fill" style="left:{meter_position:.1f}%"></div></div>
  <div class="dr-meter-scale"><span>0 · very sure</span><span>dashed line = review threshold</span><span>1 · guessing</span></div>
  <div class="dr-flag dr-flag-{flag_class}">{flag_text}</div>
</div>
"""


# =========================================================================
#  The two functions the interface calls (same logic as before)
# =========================================================================

def predict(image_path):
    if image_path is None:
        return None, message_card("Please upload a fundus image first."), None, None, []

    image = preprocess_image(image_path, size=224, use_ben_graham=USE_BEN_GRAHAM)
    if image is None:
        return (None,
                message_card("This image failed the quality checks (unreadable, too blurry or too dark). "
                             "Please try another photograph."),
                None, None, [])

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
        uncertainty_status = "UNKNOWN"
    elif uncertainty >= review_threshold:
        uncertainty_status = "HIGH"
    else:
        uncertainty_status = "LOW"

    card = result_card(predicted_class, confidence, uncertainty,
                       float(result["spread"][0]), review_threshold, uncertainty_status)

    class_probs = {f"{i} - {GRADE_NAMES[i]}": float(result["mean_probs"][0][i]) for i in range(5)}

    advisor_context = {
        "session_id": str(uuid.uuid4()),
        "grade": predicted_class,
        "grade_name": GRADE_NAMES[predicted_class],
        "confidence": f"{confidence:.1%}",
        "uncertainty_status": uncertainty_status,
    }
    return overlay, card, class_probs, advisor_context, []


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


# =========================================================================
#  Page layout
# =========================================================================

# Gradio 6 moved theme/css from gr.Blocks(...) to demo.launch(...). This keeps both working.
GRADIO_MAJOR = int(gr.__version__.split(".")[0])
BLOCKS_KWARGS = {"title": "Diabetic Retinopathy Screening Assistant"}
LAUNCH_KWARGS = {}
if GRADIO_MAJOR >= 6:
    LAUNCH_KWARGS.update(theme=THEME, css=CSS)
else:
    BLOCKS_KWARGS.update(theme=THEME, css=CSS)

with gr.Blocks(**BLOCKS_KWARGS) as demo:
    gr.HTML(HERO_HTML)
    advisor_state = gr.State(None)

    with gr.Row(equal_height=False):
        with gr.Column(scale=5):
            image_input = gr.Image(type="filepath", label="Fundus image",
                                   sources=["upload", "clipboard"], height=330)
            analyze_button = gr.Button("Analyze image", variant="primary", size="lg")
            with gr.Accordion("What do these numbers mean?", open=False):
                gr.Markdown(
                    "- **Grade 0-4:** 0 = no diabetic retinopathy, 4 = proliferative (most severe).\n"
                    "- **Confidence:** the average probability the model gives to its predicted grade.\n"
                    "- **Uncertainty:** 0 means the model is very sure, 1 means it is guessing. "
                    "Above the dashed line, the image is flagged for review by a doctor.\n"
                    "- **Heatmap (Grad-CAM):** warmer colours show the areas that influenced the grade most."
                )
        with gr.Column(scale=7):
            result_output = gr.HTML(PLACEHOLDER_HTML)
            with gr.Row():
                cam_output = gr.Image(label="Heatmap Visualization (Grad-CAM)", height=300)
                probs_output = gr.Label(label="Probability of each grade", num_top_classes=5)

    gr.Markdown("## Ask the advisor\nAsk about the result: causes, effects, tests and treatments. "
                "Answers come from clinical guidelines.")
    with gr.Row():
        question_buttons = [gr.Button(q, size="sm") for q in SUGGESTED_QUESTIONS]

    chatbot = gr.Chatbot(height=400, render=False,
                         placeholder="Analyze an image first, then ask the advisor about the result.")
    chat_textbox = gr.Textbox(placeholder="Ask about this result...", render=False)
    gr.ChatInterface(
        fn=advise,
        chatbot=chatbot,
        additional_inputs=[advisor_state],
        textbox=chat_textbox,
    )
    # clicking a suggested question puts it in the chat box
    for button, question in zip(question_buttons, SUGGESTED_QUESTIONS):
        button.click(lambda q=question: q, inputs=None, outputs=chat_textbox)

    gr.HTML(FOOTER_HTML)

    analyze_button.click(
        fn=predict,
        inputs=image_input,
        outputs=[cam_output, result_output, probs_output, advisor_state, chatbot],
    )

if __name__ == "__main__":
    demo.launch(**LAUNCH_KWARGS)