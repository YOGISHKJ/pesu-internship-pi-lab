"""
app.py
------
Flask web app that:
  1. Lets the user upload a pumpkin leaf image.
  2. Runs it through the distilled StudentModel (fast, lightweight).
  3. Shows the predicted disease + confidence + pesticide recommendation.

Usage:
    python app.py
Then open http://127.0.0.1:5000 in your browser.

Requires model/student.pth to exist (i.e. run train_teacher.py then
train_distillation.py first).
"""

import os
import uuid
import json
import urllib.request
try:
    from google import genai
except Exception:
    genai = None

def load_env():
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if os.path.exists(env_path):
        try:
            with open(env_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        key, val = line.split("=", 1)
                        os.environ[key.strip()] = val.strip()
            print("Loaded environment variables from local .env file.")
        except Exception as e:
            print(f"Error loading .env file: {e}")

load_env()

import torch
import torch.nn.functional as F
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
from PIL import Image
from werkzeug.utils import secure_filename

import config
from models import StudentModel
from dataset import get_transforms
from gradcam import generate_gradcam, overlay_heatmap


ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}

app = Flask(__name__)
app.secret_key = "pumpkin-disease-detection-secret-key"  # change in production
app.config["UPLOAD_FOLDER"] = config.UPLOAD_DIR
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB max upload

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
transform = get_transforms(train=False)

# ---------------------------------------------------------------------
# Load the distilled student model once at startup
# ---------------------------------------------------------------------
model = None
class_names = config.CLASS_NAMES

def load_model():
    """Load the distilled student model in a robust way.

    Supports checkpoints saved as:
      - a dict with keys {"model_state", "class_names"}
      - a plain state_dict (mapping of parameter names -> tensors)
      - other common variants such as {"state_dict": ...}

    If loading fails, `model` remains None and a warning is printed.
    """
    global model, class_names
    try:
        if not os.path.exists(config.STUDENT_WEIGHTS):
            print(f"WARNING: {config.STUDENT_WEIGHTS} not found. "
                  f"Place your distilled student weights at this path and restart the app.")
            model = None
            return

        ckpt = torch.load(config.STUDENT_WEIGHTS, map_location=device)

        # Determine class_names and the actual state_dict
        state_dict = None
        if isinstance(ckpt, dict):
            # Preferred keys saved by training scripts
            if "model_state" in ckpt:
                state_dict = ckpt["model_state"]
            elif "state_dict" in ckpt:
                state_dict = ckpt["state_dict"]
            else:
                # Maybe the dict itself is a raw state_dict
                if all(hasattr(v, "size") or hasattr(v, "shape") for v in ckpt.values()):
                    state_dict = ckpt
                else:
                    # Try common alternatives
                    for alt in ("student_state_dict", "model", "network"):
                        if alt in ckpt and isinstance(ckpt[alt], dict):
                            state_dict = ckpt[alt]
                            break

            class_names = ckpt.get("class_names", config.CLASS_NAMES)
        else:
            # ckpt might already be a state_dict tensor mapping
            state_dict = ckpt

        if state_dict is None:
            raise RuntimeError("No valid model state found inside checkpoint file.")

        m = StudentModel(num_classes=len(class_names))
        m.load_state_dict(state_dict)
        m.to(device)
        m.eval()
        model = m
        print(f"Loaded distilled student model from {config.STUDENT_WEIGHTS} on device={device}. Classes: {class_names}")

    except Exception as e:
        model = None
        print(f"ERROR loading student model from {config.STUDENT_WEIGHTS}: {e}")
        import traceback
        traceback.print_exc()

load_model()


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def predict_image(image_path):
    """Run inference on a single image file. Returns (label, confidence, all_probs dict)."""
    img = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1).squeeze(0).cpu()

    confidence, pred_idx = torch.max(probs, dim=0)
    label = class_names[pred_idx.item()]
    all_probs = {class_names[i]: float(probs[i]) for i in range(len(class_names))}
    return label, float(confidence.item()), all_probs


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", model_loaded=(model is not None))


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        flash("Model not loaded. Train the model first (see README).", "error")
        return redirect(url_for("index"))

    if "image" not in request.files:
        flash("No file selected.", "error")
        return redirect(url_for("index"))

    file = request.files["image"]
    if file.filename == "":
        flash("No file selected.", "error")
        return redirect(url_for("index"))

    if not allowed_file(file.filename):
        flash("Unsupported file type. Please upload a PNG/JPG/JPEG/WEBP image.", "error")
        return redirect(url_for("index"))

    # Save with a unique name to avoid collisions
    ext = file.filename.rsplit(".", 1)[1].lower()
    unique_name = f"{uuid.uuid4().hex}.{ext}"
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)
    file.save(save_path)

    try:
        label, confidence, all_probs = predict_image(save_path)
    except Exception as e:
        flash(f"Error processing image: {e}", "error")
        return redirect(url_for("index"))

    # Generate Grad-CAM visualization (always attempt even for low confidence)
    gradcam_filename = None
    try:
        # Prepare tensor for Grad-CAM using same transform
        img_pil = Image.open(save_path).convert("RGB")
        tensor = transform(img_pil).unsqueeze(0).to(device)

        # Determine predicted class index
        import torch as _torch
        with _torch.no_grad():
            logits = model(tensor)
        pred_idx = int(logits.argmax(dim=1).item())

        # Need gradients for Grad-CAM so run generate without disabling grad
        heatmap = generate_gradcam(model, tensor, target_class=pred_idx, device=device)
        overlay = overlay_heatmap(img_pil, heatmap, alpha=0.45)

        # Save with unique name under static/gradcam
        import uuid as _uuid
        gradcam_filename = f"{_uuid.uuid4().hex}.png"
        gradcam_path = os.path.join(config.GRADCAM_DIR, gradcam_filename)
        overlay.save(gradcam_path)
    except Exception as e:
        print(f"Grad-CAM generation failed: {e}")
        gradcam_filename = None

    recommendation = config.RECOMMENDATIONS.get(label, config.DEFAULT_RECOMMENDATION)

    # Sort probabilities for display (highest first)
    sorted_probs = sorted(all_probs.items(), key=lambda kv: kv[1], reverse=True)

    return render_template(
        "result.html",
        image_url=url_for("static", filename=f"uploads/{unique_name}"),
        label=label,
        confidence=round(confidence * 100, 2),
        recommendation=recommendation,
        gradcam_url=(url_for("static", filename=f"gradcam/{gradcam_filename}") if gradcam_filename else None),
        recommendation_json=json.dumps(recommendation),
        sorted_probs=[(name, round(p * 100, 2)) for name, p in sorted_probs],
    )


@app.route("/recommendation", methods=["GET"], endpoint="recommendation")
def recommendation_page():
    """Render a dedicated recommendation page for a predicted label.

    Expects a `label` query parameter. Optionally accepts `image_url` and
    `gradcam_url` to display the associated images.
    """
    label = request.args.get("label")
    image_url = request.args.get("image_url")
    gradcam_url = request.args.get("gradcam_url")
    if not label:
        flash("No label provided for recommendation page.", "error")
        return redirect(url_for("index"))

    recommendation = config.RECOMMENDATIONS.get(label, config.DEFAULT_RECOMMENDATION)
    return render_template("recommendation.html", label=label, recommendation=recommendation, image_url=image_url, gradcam_url=gradcam_url)


@app.route("/condition", methods=["GET"], endpoint="condition")
def condition_page():
    """Render a focused page that shows the detected condition, image and Grad-CAM."""
    label = request.args.get("label")
    image_url = request.args.get("image_url")
    gradcam_url = request.args.get("gradcam_url")
    if not label:
        flash("No label provided for condition page.", "error")
        return redirect(url_for("index"))

    # Try to fetch recommendation data too so the page can link to it.
    recommendation = config.RECOMMENDATIONS.get(label, config.DEFAULT_RECOMMENDATION)
    return render_template("condition.html", label=label, image_url=image_url, gradcam_url=gradcam_url, recommendation=recommendation)


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json() or {}
    message = data.get("message", "").strip()
    lang = data.get("lang", "en").lower()
    if lang not in ["en", "hi", "kn"]:
        lang = "en"

    # 1. Try Gemini API if key is present (user-supplied key takes priority)
    user_api_key = data.get("apiKey", "").strip()
    api_key = user_api_key or os.environ.get("GEMINI_API_KEY")
    api_key_provided_by_user = bool(user_api_key)

    if api_key:
        try:
            prompt = (
                f"You are a helpful, friendly agricultural assistant specialized in pumpkin farming and crop protection. "
                f"The user is asking in language '{lang}'. Please reply in '{lang}' only. "
                f"Keep your reply clear, concise (2-4 sentences max), and directly address their query. "
                f"Do not use complex markdown formatting. Question: {message}"
            )

            # Prefer using the official google-genai client if installed.
            if genai is None:
                raise RuntimeError("google-genai package not installed")

            client = genai.Client(api_key=api_key)
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
            )

            # client may expose a `text` attribute, otherwise stringify response
            text = getattr(response, "text", None)
            if text is None:
                text = str(response)

            return jsonify({"response": text})

        except Exception as e:
            print(f"Gemini API error (falling back to rule-based): {e}")
            if api_key_provided_by_user:
                return jsonify({
                    "response": f"⚠️ Gemini API Error: Could not generate response. Please check your API key. (Details: {e})",
                    "error": str(e)
                }), 400

    # 2. Rule-based Fallback Chatbot
    msg_lower = message.lower()
    
    def matches_any(keywords):
        return any(kw in msg_lower for kw in keywords)

    powdery_kws = ["powdery", "mildi", "पाउडरी", "मिलड्यू", "ಪೌಡರಿ", "ಮಿಲ್ಡ್ಯೂ", "white", "सफेद", "ಬಿಳಿ"]
    downy_kws = ["downy", "डाउनी", "ಡೌನಿ", "yellow spots", "पीले धब्बे", "ಹಳದಿ ಕಲೆ"]
    bacterial_kws = ["bacterial", "spot", "बैक्टीरियल", "धब्बा", "ಬ್ಯಾಕ್ಟೀರಿಯಾ", "ಕಲೆ", "black spot", "काले धब्बे"]
    mosaic_kws = ["mosaic", "virus", "मोज़ेक", "वायरस", "ಮೊಸಾಯಿಕ್", "ವೈರಸ್", "aphid", "कीट वाहक", "ಗಿಡಹೇನು"]
    healthy_kws = ["healthy", "स्वस्व", "स्वस्थ", "ಆರೋಗ್ಯಕರ", "good leaf", "अच्छा पत्ता", "ಒಳ್ಳೆಯ ಎಲೆ"]
    pesticide_kws = ["pesticide", "treatment", "medicine", "cure", "spray", "chemical", "insecticide", "fungicide", "कीटनाशक", "दवा", "उपचार", "इलाज", "ಕೀಟನಾಶಕ", "ಔಷಧ", "ಚಿಕಿತ್ಸೆ"]
    care_kws = ["care", "tip", "prevent", "water", "spacing", "fertilizer", "देखभाल", "सुझाव", "पानी", "खाद", "ಆರೈಕೆ", "ಸಲಹೆ", "ಗೊಬ್ಬರ"]

    responses = {
        "en": {
            "hello": "Hello! I am your Pumpkin Leaf Assistant. Ask me about pumpkin diseases, care tips, or treatment options.",
            "powdery": "Powdery Mildew causes a white, powdery coating on leaves. Recommended Treatments: Wettable Sulphur (Sulphur 80% WP), Karathane (Dinocap), Score (Difenoconazole), Topas (Penconazole), or Nativo (Trifloxystrobin + Tebuconazole). Ensure goodSpacing between plants.",
            "downy": "Downy Mildew shows angular yellow spots on top of leaves with white/grey fuzzy growth underneath. Recommended Treatments: Ridomil Gold MZ (Metalaxyl + Mancozeb), Curzate M8 (Cymoxanil + Mancozeb), Acrobat MZ (Dimethomorph + Mancozeb), or Revus (Mandipropamid).",
            "bacterial": "Bacterial Leaf Spot causes small dark spots with a yellow halo. Recommended Treatments: Copper Oxychloride, Copper Hydroxide, Bordeaux Mixture (Copper Oxychloride 50% WP, Copper Hydroxide, Copper Sulfate + Lime) or Streptocycline + Copper Oxychloride (Streptomycin + Tetracycline).",
            "mosaic": "Mosaic Disease is a viral infection causing leaf mottling/curling. No direct chemical cure exists. Control aphid/whitefly vectors using Confidor (Imidacloprid), Actara (Thiamethoxam), Sivanto Prime (Flupyradifurone), or organic Neem Oil (Azadirachtin).",
            "healthy": "A healthy pumpkin plant has uniform green leaves. Keep monitoring weekly, ensure balanced watering, and provide plenty of sunlight. No pesticide required.",
            "pesticide": "For Powdery Mildew, use Wettable Sulphur or Nativo. For Downy Mildew, apply Ridomil Gold MZ or Revus. For Bacterial Spot, spray Copper Oxychloride or Streptocycline. For Mosaic Disease vector control, use Confidor, Actara, or Neem Oil. Always follow label directions.",
            "care": "Pumpkin care tips: 1. Water at the base (soil level), avoiding leaves to prevent fungus. 2. Space plants at least 3-4 feet apart. 3. Use balanced organic fertilizers. 4. Monitor leaves weekly.",
            "default": "I'm here to help with pumpkin leaf issues. You can ask about: Powdery Mildew, Downy Mildew, Bacterial Leaf Spot, Mosaic Disease, general care tips, or pesticide recommendations."
        },
        "hi": {
            "hello": "नमस्ते! मैं आपका कद्दू पत्ता सहायक हूँ। मुझसे कद्दू की बीमारियों, देखभाल के सुझावों या उपचार के विकल्पों के बारे में पूछें।",
            "powdery": "पाउडरी मिल्ड्यू पत्तियों पर एक सफेद, पाउडर जैसी परत बनाता है। अनुशंसित उपचार: घुलनशील गंधक (सल्फर 80% डब्ल्यूपी), कराथेन (डिनोकाप), स्कोर (डिफेनोकोनाज़ोल), टोपाज़ (पेनकोनाज़ोल), या नेटिवो (ट्राइफ्लोक्सीस्ट्रोबिन + टेबुकोनाज़ोल)। पौधों के बीच हवा का प्रवाह सुनिश्चित करें।",
            "downy": "डाउनी मिल्ड्यू पत्तियों के ऊपर पीले धब्बे और नीचे धूसर रोएंदार वृद्धि बनाता है। अनुशंसित उपचार: रिडोमिल गोल्ड एमजीड (मेटालेक्सिल + मैनकोज़ेब), कर्ज़ेट एम8 (साइमोक्सानिल + मैनकोज़ेब), एक्रोबेट एमजीड (डिमेथॉमोर्फ + मैनकोज़ेब), या रेवस (मैंडिप्रोपेमिड)।",
            "bacterial": "बैक्टीरियल लीफ स्पॉट पत्तियों पर छोटे काले धब्बे बनाता है। अनुशंसित उपचार: कॉपर ऑक्सीक्लोराइड, कॉपर हाइड्रोक्साइड, बोर्डो मिश्रण (कॉपर ऑक्सीक्लोराइड 50% डब्ल्यूपी, कॉपर हाइड्रोक्साइड, कॉपर सल्फेट + चूना) या स्ट्रेप्टोसाइक्लिन + कॉपर ऑक्सीक्लोराइड (मार्क-माइसिन + टेट्रासाइक्लिन) लगाएं।",
            "mosaic": "मोज़ेक रोग एक वायरल संक्रमण है। इसका कोई सीधा इलाज नहीं है; एफिड्स/सफेद मक्खियों (कीट वाहक) को नियंत्रित करने के लिए कॉन्फिडोर (इमिडाक्लोप्रिड), एक्टारा (थायमेथॉक्सम), सिवांतो प्राइम (फ्लूपीराडीफ्यूरॉन), या जैविक नीम तेल (एजाडिरेक्टिन) का उपयोग करें।",
            "healthy": "स्वस्थ कद्दू के पौधे की पत्तियां समान रूप से हरी होती हैं। हर हफ्ते निगरानी रखें, संतुलित सिंचाई करें और पर्याप्त धूप प्रदान करें। किसी कीटनाशक की आवश्यकता नहीं है।",
            "pesticide": "पाउडरी मिल्ड्यू के लिए घुलनशील गंधक या नेटिवो का उपयोग करें। डाउनी मिल्ड्यू के लिए रिडोमिल गोल्ड एमजीड या रेवस लगाएं। बैक्टीरियल स्पॉट के लिए कॉपर ऑक्सीक्लोराइड या स्ट्रेप्टोसाइक्लिन लगाएं। मोज़ेक वाहकों के लिए कॉन्फिडोर, एक्टारा, या नीम तेल लगाएं।",
            "care": "कद्दू की देखभाल के सुझाव: 1. पत्तियों को भीगने से बचाने के लिए जड़ में पानी दें। 2. पौधों के बीच कम से कम 3-4 फीट की दूरी रखें। 3. संतुलित जैविक खाद का प्रयोग करें। 4. हर हफ्ते पत्तियों की जांच करें।",
            "default": "मैं कद्दू के पत्तों से जुड़ी समस्याओं में आपकी मदद कर सकता हूँ। आप पूछ सकते हैं: पाउडरी मिल्ड्यू, डाउनी मिल्ड्यू, बैक्टीरियल स्पॉट, मोज़ेक वायरस, कद्दू की देखभाल, या कीटनाशक दवाओं के बारे में।"
        },
        "kn": {
            "hello": "ನಮಸ್ಕಾರ! ನಾನು ನಿಮ್ಮ ಕುಂಬಳಕಾಯಿ ಎಲೆ ಸಹಾಯಕ. ಕುಂಬಳಕಾಯಿ ಗಿಡದ ರೋಗಗಳು, ಆರೈಕೆ ಸಲಹೆಗಳು ಅಥವಾ ಔಷಧಗಳ ಬಗ್ಗೆ ಕೇಳಿ.",
            "powdery": "ಪೌಡರಿ ಮಿಲ್ಡ್ಯೂ (Powdery Mildew) ಎಲೆಗಳ ಮೇಲೆ ಬಿಳಿ ಪುಡಿಯ ಪದರವನ್ನು ಉಂಟುಮಾಡುತ್ತದೆ. ಚಿಕಿತ್ಸೆ: ಗಂಧಕ ಆಧಾರಿತ ಶಿಲೀಂಧ್ರನಾಶಕ (ಉದಾಹರಣೆಗೆ ವೆಟಬಲ್ ಸಲ್ಫರ್ 80% WP) ಅಥವಾ ಬೇವಿನ ಎಣ್ಣೆ ಸಿಂಪಡಿಸಿ. ಗಿಡಗಳ ನಡುವೆ ಸರಿಯಾದ ಅಂತರವಿರಲಿ.",
            "downy": "ಡೌನಿ ಮಿಲ್ಡ್ಯೂ (Downy Mildew) ಎಲೆಗಳ ಮೇಲ್ಭಾಗದಲ್ಲಿ ಹಳದಿ ಕಲೆಗಳು ಮತ್ತು ಕೆಳಭಾಗದಲ್ಲಿ ಬೂದು ಬಣ್ಣದ ಬೆಳವಣಿಗೆಯನ್ನು ಉಂಟುಮಾಡುತ್ತದೆ. ಚಿಕಿತ್ಸೆ: ತಾಮ್ರದ ಶಿಲೀಂಧ್ರನಾಶಕ ಅಥವಾ ಮ್ಯಾಂಡಿಪ್ರೊಪಮಿಡ್ ಬಳಸಿ. ಎಲೆಗಳ ಮೇಲೆ ನೀರು ಬೀಳದಂತೆ ನೋಡಿಕೊಳ್ಳಿ.",
            "bacterial": "ಬ್ಯಾಕ್ಟೀರಿಯಾ ಎಲೆ ಕಲೆ ರೋಗವು (Bacterial Leaf Spot) ಹಳದಿ ವೃತ್ತದೊಂದಿಗೆ ಸಣ್ಣ ಕಪ್ಪು ಕಲೆಗಳನ್ನು ಉಂಟುಮಾಡುತ್ತದೆ. ಚಿಕಿತ್ಸೆ: ತಾಮ್ರ ಆಧಾರಿತ ಬ್ಯಾಕ್ಟೀರಿಯಾ ನಾಶಕ (ಉದಾಹರಣೆಗೆ ಕಾಪರ್ ಹೈಡ್ರಾಕ್ಸೈಡ್) ಬಳಸಿ. ಎಲೆಗಳಿಗೆ ನೀರು ಸುರಿಯುವುದನ್ನು ತಪ್ಪಿಸಿ.",
            "mosaic": "ಮೊಸಾಯಿಕ್ ರೋಗವು (Mosaic Disease) ಗಿಡಹೇನುಗಳಿಂದ ಹರಡುವ ವೈರಸ್ ಆಗಿದೆ, ಇದು ಎಲೆಗಳನ್ನು ಮುದುಡಿಸುತ್ತದೆ. ಇದಕ್ಕೆ ನೇರ ಚಿಕಿತ್ಸೆ ಅಲ್ಲ; ಗಿಡಹೇನುಗಳನ್ನು ನಿಯಂತ್ರಿಸಲು ಅಮಿಡಾಕ್ಲೋಪ್ರಿಡ್ 17.8% SL ಅಥವಾ ಬೇವಿನ ಎಣ್ಣೆ ಸಿಂಪಡಿಸಿ.",
            "healthy": "ಆರೋಗ್ಯಕರ ಕುಂಬಳಕಾಯಿ ಗಿಡವು ಏಕರೂಪದ ಹಸಿರು ಎಲೆಗಳನ್ನು ಹೊಂದಿರುತ್ತದೆ. ವಾರಕ್ಕೊಮ್ಮೆ ಗಮನಿಸುತ್ತಿರಿ, ನಿಯಮಿತವಾಗಿ ನೀರು ಹಾಯಿಸಿ ಮತ್ತು ಸಾಕಷ್ಟು ಸೂರ್ಯನ ಬೆಳಕು ಸಿಗುವಂತೆ ನೋಡಿಕೊಳ್ಳಿ.",
            "pesticide": "ಮಿಲ್ಡ್ಯೂ ರೋಗಗಳಿಗೆ ವೆಟಬಲ್ ಸಲ್ಫರ್ ಅಥವಾ ಕಾಪರ್ ಆಕ್ಸಿಕ್ಲೋರೈಡ್ ಬಳಸಿ. ಬ್ಯಾಕ್ಟೀರಿಯಾ ಕಲೆಗಳಿಗೆ ಕಾಪರ್ ಹೈಡ್ರಾಕ್ಸೈಡ್ ಬಳಸಿ. ವೈರಸ್ ಹರಡುವ ಗಿಡಹೇನುಗಳಿಗೆ ಅಮಿಡಾಕ್ಲೋಪ್ರಿಡ್ ಅಥವಾ ಬೇವಿನ ಎಣ್ಣೆ ಸಿಂಪಡಿಸಿ.",
            "care": "ಕುಂಬಳಕಾಯಿ ಆರೈಕೆ ಸಲಹೆಗಳು: 1. ಗಿಡದ ಬುಡಕ್ಕೆ ಮಾತ್ರ ನೀರು ಹಾಕಿ, ಎಲೆಗಳನ್ನು ಒದ್ದೆ ಮಾಡಬೇಡಿ. 2. ಗಿಡಗಳ ನಡುವೆ 3-4 ಅಡಿ ಅಂತರವಿಡಿ. 3. ಸಮತೋಲಿತ ಸಾವಯವ ಗೊಬ್ಬರ ನೀಡಿ. 4. ವಾರಕ್ಕೊಮ್ಮೆ ಎಲೆಗಳನ್ನು ಪರೀಕ್ಷಿಸಿ.",
            "default": "ನಾನು ಕುಂಬಳಕಾಯಿ ಎಲೆಗಳ ರೋಗಗಳ ನಿವಾರಣೆಗೆ ಸಹಾಯ ಮಾಡುತ್ತೇನೆ. ನೀವು ಕೇಳಬಹುದು: ಪೌಡರಿ ಮಿಲ್ಡ್ಯೂ, ಡೌನಿ ಮಿಲ್ಡ್ಯೂ, ಬ್ಯಾಕ್ಟೀರಿಯಾ ಕಲೆ ರೋಗ, ಮೊಸಾಯಿಕ್ ವೈರಸ್, ಸಾಮಾನ್ಯ ಆರೈಕೆ, ಅಥವಾ ಕೀಟನಾಶಕಗಳ ಬಗ್ಗೆ."
        }
    }

    lang_res = responses[lang]
    if matches_any(powdery_kws):
        res_text = lang_res["powdery"]
    elif matches_any(downy_kws):
        res_text = lang_res["downy"]
    elif matches_any(bacterial_kws):
        res_text = lang_res["bacterial"]
    elif matches_any(mosaic_kws):
        res_text = lang_res["mosaic"]
    elif matches_any(healthy_kws):
        res_text = lang_res["healthy"]
    elif matches_any(pesticide_kws):
        res_text = lang_res["pesticide"]
    elif matches_any(care_kws):
        res_text = lang_res["care"]
    elif matches_any(["hello", "hi", "hey", "namaste", "ನಮಸ್ಕಾರ", "नमस्ते"]):
        res_text = lang_res["hello"]
    else:
        res_text = lang_res["default"]

    return jsonify({"response": res_text})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
