"""
config.py
---------
Central configuration: paths, hyperparameters, class names, and the
disease -> pesticide/treatment recommendation knowledge base.

IMPORTANT: Edit CLASS_NAMES to EXACTLY match the folder names in your
dataset (sorted alphabetically, since torchvision.datasets.ImageFolder
assigns labels in alphabetical order of the subfolder names).
"""

import os

# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")          # dataset/<class_name>/*.jpg
MODEL_DIR = os.path.join(BASE_DIR, "model")
TEACHER_WEIGHTS = os.path.join(MODEL_DIR, "teacher.pth")
STUDENT_WEIGHTS = os.path.join(MODEL_DIR, "student.pth")
UPLOAD_DIR = os.path.join(BASE_DIR, "static", "uploads")
GRADCAM_DIR = os.path.join(BASE_DIR, "static", "gradcam")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(GRADCAM_DIR, exist_ok=True)

# ---------------------------------------------------------------------
# Training hyperparameters
# ---------------------------------------------------------------------
IMG_SIZE = 224
BATCH_SIZE = 32
NUM_WORKERS = 2
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15

TEACHER_EPOCHS = 15
TEACHER_LR = 1e-4

DISTILL_EPOCHS = 20
DISTILL_LR = 1e-3
DISTILL_TEMPERATURE = 4.0     # T in knowledge distillation soft-target loss
DISTILL_ALPHA = 0.7           # weight on distillation (soft) loss vs hard-label loss

SEED = 42

# ---------------------------------------------------------------------
# Class names — EDIT THESE to match your dataset's folder names exactly,
# in alphabetical order (this is the order ImageFolder uses internally).
# Example dataset: "Pumpkin Leaf Disease Dataset" commonly has these
# five classes. Change/add/remove to match what you actually downloaded.
# ---------------------------------------------------------------------
CLASS_NAMES = [
    "Bacterial Leaf Spot",
    "Downy Mildew",
    "Healthy Leaf",
    "Mosaic Disease",
    "Powdery_Mildew",
]

# ---------------------------------------------------------------------
# Knowledge base: disease -> {lang -> {description, symptoms, pesticide, tips}}
# Keys MUST match CLASS_NAMES exactly.
# ---------------------------------------------------------------------
RECOMMENDATIONS = {
    "Healthy Leaf": {
        "en": {
            "description": "The leaf appears healthy with no visible signs of disease.",
            "symptoms": "Uniform green color, no spots, lesions, or powdery coating.",
            "pesticide": "No treatment needed",
            "pesticides": [
                {
                    "brand": "No treatment needed",
                    "active": "Monitor crop regularly"
                }
            ],
            "tips": [
                "Continue regular watering",
                "Monitor weekly",
                "Maintain good airflow"
            ]
        },
        "hi": {
            "description": "पत्ती स्वस्थ दिखाई देती है और इस पर बीमारी के कोई लक्षण नहीं हैं।",
            "symptoms": "एक समान हरा रंग, कोई धब्बा, घाव या पाउडर जैसी परत नहीं।",
            "pesticide": "किसी उपचार की आवश्यकता नहीं है",
            "pesticides": [
                {
                    "brand": "किसी उपचार की आवश्यकता नहीं है",
                    "active": "नियमित रूप से फसल की निगरानी करें"
                }
            ],
            "tips": [
                "नियमित सिंचाई जारी रखें",
                "साप्ताहिक निगरानी करें",
                "हवा का अच्छा प्रवाह बनाए रखें"
            ]
        },
        "kn": {
            "description": "ಎಲೆಯು ಆರೋಗ್ಯಕರವಾಗಿ ಕಾಣುತ್ತದೆ ಮತ್ತು ಯಾವುದೇ ರೋಗದ ಲಕ್ಷಣಗಳು ಕಂಡುಬಂದಿಲ್ಲ.",
            "symptoms": "ಏಕರೂಪದ ಹಸಿರು ಬಣ್ಣ, ಯಾವುದೇ ಕಲೆಗಳು, ಗಾಯಗಳು ಅಥವಾ ಬಿಳಿ ಪುಡಿಯ ಪದರವಿಲ್ಲ.",
            "pesticide": "ಯಾವುದೇ ಚಿಕಿತ್ಸೆ ಅಗತ್ಯವಿಲ್ಲ",
            "pesticides": [
                {
                    "brand": "ಯಾವುದೇ ಚಿಕಿತ್ಸೆ ಅಗತ್ಯವಿಲ್ಲ",
                    "active": "ನಿಯಮಿತವಾಗಿ ಬೆಳೆಯನ್ನು ಗಮನಿಸಿ"
                }
            ],
            "tips": [
                "ನಿಯಮಿತವಾಗಿ ನೀರುಣಿಸುವುದನ್ನು ಮುಂದುವರಿಸಿ",
                "ವಾರಕ್ಕೊಮ್ಮೆ ಮೇಲ್ವಿಚಾರಣೆ ಮಾಡಿ",
                "ಉತ್ತಮ ಗಾಳಿಯಾಡುವಿಕೆಯನ್ನು ಕಾಪಾಡಿಕೊಳ್ಳಿ"
            ]
        }
    },
    "Downy Mildew": {
        "en": {
            "description": "A fungal-like (oomycete) disease causing yellow patches on the upper leaf surface and white/grey fuzzy growth underneath.",
            "symptoms": "Angular yellow-to-brown spots on top of leaves; downy white-grey growth on the underside, usually starting on older leaves.",
            "pesticide": "Mandipropamid (Revus), Copper oxychloride 50% WP, Mancozeb 75% WP, Chlorothalonil, Metalaxyl + Mancozeb (Ridomil Gold)",
            "pesticides": [
                {"brand": "Revus", "active": "Mandipropamid"},
                {"brand": "Copper oxychloride 50% WP", "active": "Copper oxychloride"},
                {"brand": "Mancozeb 75% WP", "active": "Mancozeb"},
                {"brand": "Chlorothalonil", "active": "Chlorothalonil"},
                {"brand": "Ridomil Gold", "active": "Metalaxyl + Mancozeb"}
            ],
            "tips": [
                "Spray every 7–10 days early morning",
                "Alternate chemicals to prevent resistance",
                "Avoid overhead irrigation",
                "Remove infected leaves",
                "Rotate crops"
            ]
        },
        "hi": {
            "description": "एक फंगस जैसी (ओमीसीट) बीमारी जो पत्ती की ऊपरी सतह पर पीले धब्बे और नीचे सफेद/धूसर रोएंदार वृद्धि का कारण बनती है।",
            "symptoms": "पत्तियों के ऊपर कोणीय पीले-से-भूरे रंग के धब्बे; नीचे की तरफ सफेद-धूसर रोएंदार परत, आमतौर पर पुरानी पत्तियों से शुरू होती है।",
            "pesticide": "मैंडिप्रोपेमिड (रेवस), कॉपर ऑक्सीक्लोराइड 50% डब्ल्यूपी, मैनकोजेब 75% डब्ल्यूपी, क्लोरोथालोनिल, मेटलैक्सिल + मैनकोजेब (रिडोमिल गोल्ड)",
            "pesticides": [
                {"brand": "रेवस", "active": "मैंडिप्रोपेमिड"},
                {"brand": "कॉपर ऑक्सीक्लोराइड 50% डब्ल्यूपी", "active": "कॉपर ऑक्सीक्लोराइड"},
                {"brand": "मैनकोजेब 75% डब्ल्यूपी", "active": "मैनकोजेब"},
                {"brand": "क्लोरोथालोनिल", "active": "क्लोरोथालोनिल"},
                {"brand": "रिडोमिल गोल्ड", "active": "मेटालैक्सिल + मैनकोजेब"}
            ],
            "tips": [
                "सुबह-सुबह हर 7-10 दिनों में छिड़काव करें",
                "प्रतिरोध को रोकने के लिए रसायनों को बदल-बदल कर उपयोग करें",
                "ऑवरहेड सिंचाई से बचें",
                "संक्रमित पत्तियों को हटा दें",
                "फसल चक्र अपनाएं"
            ]
        },
        "kn": {
            "description": "ಎಲೆಯ ಮೇಲ್ಭಾಗದಲ್ಲಿ ಹಳದಿ ಕಲೆಗಳು ಮತ್ತು ಕೆಳಭಾಗದಲ್ಲಿ ಬಿಳಿ/ಬೂದು ಬಣ್ಣದ ಮೃದುವಾದ ಬೆಳವಣಿಗೆಯನ್ನು ಉಂಟುಮಾಡುವ ಒಂದು ಶಿಲೀಂಧ್ರ ತರಹದ ರೋಗ.",
            "symptoms": "ಎಲೆಗಳ ಮೇಲ್ಭಾಗದಲ್ಲಿ ಕೋನೀಯ ಹಳದಿಯಿಂದ ಕಂದು ಬಣ್ಣದ ಕಲೆಗಳು; ಕೆಳಭಾಗದಲ್ಲಿ ಬಿಳಿ-ಬೂದು ಬಣ್ಣದ ಪುಡಿ ಬೆಳವಣಿಗೆ, ಸಾಮಾನ್ಯವಾಗಿ ಹಳೆಯ ಎಲೆಗಳಲ್ಲಿ ಪ್ರಾರಂಭವಾಗುತ್ತದೆ.",
            "pesticide": "ಮ್ಯಾಂಡಿಪ್ರೊಪಮಿಡ್ (ರೇವಸ್), ಕಾಪರ್ ಆಕ್ಸಿಕ್ಲೋರೈಡ್ 50% WP, ಮ್ಯಾಂಕೊಜೆಬ್ 75% WP, ಕ್ಲೋರೊಥಲೋನಿಲ್, ಮೆಟಾಲಾಕ್ಸಿಲ್ + ಮ್ಯಾಂಕೊಜೆಬ್ (ರಿಡೋಮಿಲ್ ಗೋಲ್ಡ್)",
            "pesticides": [
                {"brand": "ರೇವಸ್", "active": "ಮ್ಯಾಂಡಿಪ್ರೊಪಮಿಡ್"},
                {"brand": "ಕಾಪರ್ ಆಕ್ಸಿಕ್ಲೋರೈಡ್ 50% WP", "active": "ಕಾಪರ್ ಆಕ್ಸಿಕ್ಲೋರೈಡ್"},
                {"brand": "ಮ್ಯಾಂಕೊಜೆಬ್ 75% WP", "active": "ಮ್ಯಾಂಕೊಜೆಬ್"},
                {"brand": "ಕ್ಲೋರೊಥಲೋನಿಲ್", "active": "ಕ್ಲೋರೊಥಲೋನಿಲ್"},
                {"brand": "ರಿಡೋಮಿಲ್ ಗೋಲ್ಡ್", "active": "ಮೆಟಾಲಾಕ್ಸಿಲ್ + ಮ್ಯಾಂಕೊಜೆಬ್"}
            ],
            "tips": [
                "ಮುಂಜಾನೆ ಪ್ರತಿ 7-10 ದಿನಗಳಿಗೊಮ್ಮೆ ಸಿಂಪಡಿಸಿ",
                "ರೋಗನಿರೋಧಕ ಶಕ್ತಿ ತಡೆಗಟ್ಟಲು ರಾಸಾಯನಿಕಗಳನ್ನು ಬದಲಾಯಿಸಿ",
                "ಮೇಲ್ಭಾಗದ ನೀರಾವರಿಯನ್ನು ತಪ್ಪಿಸಿ",
                "ಸೋಂಕಿತ ಎಲೆಗಳನ್ನು ತೆಗೆದುಹಾಕಿ",
                "ಬೆಳೆ ಸರದಿ ಅನುಸರಿಸಿ"
            ]
        }
    },
    "Powdery_Mildew": {
        "en": {
            "description": "A fungal disease producing a white, powdery coating on leaves and stems, common in warm, humid conditions.",
            "symptoms": "White powdery patches on leaf surfaces, stems, and sometimes fruit; leaves may yellow and curl as infection progresses.",
            "pesticide": "Wettable Sulfur 80% WP, Myclobutanil (Systhane), Triadimefon (Bayleton), Tebuconazole, Neem oil or Potassium bicarbonate for mild infection",
            "pesticides": [
                {"brand": "Wettable Sulfur 80% WP", "active": "Sulfur"},
                {"brand": "Systhane", "active": "Myclobutanil"},
                {"brand": "Bayleton", "active": "Triadimefon"},
                {"brand": "Tebuconazole", "active": "Tebuconazole"},
                {"brand": "Neem oil / Potassium bicarbonate", "active": "For mild infection"}
            ],
            "tips": [
                "Spray at first sign of white patches every 7–14 days",
                "Avoid excess nitrogen fertilizer",
                "Space plants for airflow"
            ]
        },
        "hi": {
            "description": "एक कवक जनित बीमारी जो पत्तियों और तनों पर एक सफेद, पाउडर जैसी परत बनाती है, जो गर्म और आर्द्र परिस्थितियों में आम है।",
            "symptoms": "पत्ती की सतहों, तनों और कभी-कभी फलों पर सफेद पाउडर जैसे धब्बे; संक्रमण बढ़ने पर पत्तियां पीली और मुड़ सकती हैं।",
            "pesticide": "घुलनशील सल्फर 80% डब्ल्यूपी, माइक्लोबुटानिल (सिस्टेन), ट्रायडेमेफोन (बेलेटन), टेबुकोनाज़ोल, हल्के संक्रमण के लिए नीम का तेल या पोटेशियम बाइकार्बोनेट",
            "pesticides": [
                {"brand": "घुलनशील सल्फर 80% डब्ल्यूपी", "active": "सल्फर"},
                {"brand": "सिस्टेन", "active": "माइक्लोबुटानिल"},
                {"brand": "बेलेटन", "active": "ट्रायडेमेफोन"},
                {"brand": "टेबुकोनाज़ोल", "active": "टेबुकोनाज़ोल"},
                {"brand": "नीम का तेल / पोटेशियम बाइकार्बोनेट", "active": "हल्के संक्रमण के लिए"}
            ],
            "tips": [
                "सफेद धब्बे दिखने पर हर 7-14 दिनों में छिड़काव करें",
                "अत्यधिक नाइट्रोजन उर्वरक से बचें",
                "हवा के प्रवाह के लिए पौधों के बीच पर्याप्त स्थान रखें"
            ]
        },
        "kn": {
            "description": "ಬೆಚ್ಚಗಿನ ಮತ್ತು ಆರ್ದ್ರ ವಾತಾವರಣದಲ್ಲಿ ಸಾಮಾನ್ಯವಾಗಿ ಕಂಡುಬರುವ, ಎಲೆಗಳು ಮತ್ತು ಕಾಂಡಗಳ ಮೇಲೆ ಬಿಳಿ ಪುಡಿಯಂತಹ ಪದರವನ್ನು ಉಂಟುಮಾಡುವ ಶಿಲೀಂಧ್ರ ರೋಗ.",
            "symptoms": "ಎಲೆಯ ಮೇಲ್ಮೈ, ಕಾಂಡಗಳು ಮತ್ತು ಕೆಲವೊಮ್ಮೆ ಹಣ್ಣುಗಳ ಮೇಲೆ ಬಿಳಿ ಪುಡಿಯ ಕಲೆಗಳು; ರೋಗ ಉಲ್ಬಣಗೊಂಡಂತೆ ಎಲೆಗಳು ಹಳದಿಯಾಗಿ ಮುದುಡಬಹುದು.",
            "pesticide": "ವೆಟಬಲ್ ಸಲ್ಫರ್ 80% WP, ಮೈಕ್ಲೋಬುಟಾನಿಲ್ (ಸಿಸ್ಟೇನ್), ಟ್ರೈಯಾಡಿಮೆಫೋನ್ (ಬೇಲೆಟನ್), ಟೆಬುಕೊನಜೋಲ್, ಸೌಮ್ಯ ಸೋಂಕಿಗೆ ಬೇವಿನ ಎಣ್ಣೆ ಅಥವಾ ಪೊಟ್ಯಾಸಿಯಮ್ ಬೈಕಾರ್ಬನೇಟ್",
            "pesticides": [
                {"brand": "ವೆಟಬಲ್ ಸಲ್ಫರ್ 80% WP", "active": "ಸಲ್ಫರ್"},
                {"brand": "ಸಿಸ್ಟೇನ್", "active": "ಮೈಕ್ಲೋಬುಟಾನಿಲ್"},
                {"brand": "ಬೇಲೆಟನ್", "active": "ಟ್ರೈಯಾಡಿಮೆಫೋನ್"},
                {"brand": "ಟೆಬುಕೊನಜೋಲ್", "active": "ಟೆಬುಕೊನಜೋಲ್"},
                {"brand": "ಬೇವಿನ ಎಣ್ಣೆ / ಪೊಟ್ಯಾಸಿಯಮ್ ಬೈಕಾರ್ಬನೇಟ್", "active": "ಸೌಮ್ಯ ಸೋಂಕಿಗೆ"}
            ],
            "tips": [
                "ಬಿಳಿ ಕಲೆಗಳು ಕಂಡ ತಕ್ಷಣ ಪ್ರತಿ 7-14 ದಿನಗಳಿಗೊಮ್ಮೆ ಸಿಂಪಡಿಸಿ",
                "ಹೆಚ್ಚು ಸಾರಜನಕ ಗೊಬ್ಬರ ನೀಡುವುದನ್ನು ತಪ್ಪಿಸಿ",
                "ಗಾಳಿಯಾಡಲು ಗಿಡಗಳ ನಡುವೆ ಅಂತರವಿಡಿ"
            ]
        }
    },
    "Bacterial Leaf Spot": {
        "en": {
            "description": "A bacterial infection causing small, dark, water-soaked spots on leaves that can merge and cause defoliation.",
            "symptoms": "Small angular, water-soaked spots that turn brown/black with a yellow halo; spots may merge to form larger necrotic patches.",
            "pesticide": "Copper hydroxide (Kocide), Copper oxychloride, Streptomycin sulfate (where approved), Bordeaux mixture",
            "pesticides": [
                {"brand": "Kocide", "active": "Copper hydroxide"},
                {"brand": "Copper oxychloride", "active": "Copper oxychloride"},
                {"brand": "Streptomycin sulfate", "active": "Antibiotic (where approved)"},
                {"brand": "Bordeaux mixture", "active": "Copper sulfate + Lime"}
            ],
            "tips": [
                "Spray every 7 days during wet weather",
                "Avoid overhead watering",
                "Remove infected debris",
                "Use certified seeds",
                "Practice crop rotation"
            ]
        },
        "hi": {
            "description": "एक जीवाणु संक्रमण जो पत्तियों पर छोटे, काले, पानी से भीगे धब्बे पैदा करता है जो आपस में मिलकर पत्तियां गिराने का कारण बन सकते हैं।",
            "symptoms": "छोटे कोणीय, पानी से भीगे धब्बे जो पीले प्रभामंडल (halo) के साथ भूरे/काले हो जाते हैं; धब्बे मिलकर बड़े मृत क्षेत्र बना सकते हैं।",
            "pesticide": "कॉपर हाइड्रॉक्साइड (कोसाइड), कॉपर ऑक्सीक्लोराइड, स्ट्रेप्टोमाइसिन सल्फेट (जहाँ स्वीकृत हो), बोर्डो मिश्रण",
            "pesticides": [
                {"brand": "कोसाइड", "active": "कॉपर हाइड्रॉक्साइड"},
                {"brand": "कॉपर ऑक्सीक्लोराइड", "active": "कॉपर ऑक्सीक्लोराइड"},
                {"brand": "स्ट्रेप्टोमाइसिन सल्फेट", "active": "एंटीबायोटिक (जहाँ स्वीकृत हो)"},
                {"brand": "बोर्डो मिश्रण", "active": "कॉपर सल्फेट + चूना"}
            ],
            "tips": [
                "गीले मौसम में हर 7 दिनों में छिड़काव करें",
                "ओवरहेड पानी देने से बचें",
                "संक्रमित मलबे को हटा दें",
                "प्रमाणित बीजों का उपयोग करें",
                "फसल चक्र का अभ्यास करें"
            ]
        },
        "kn": {
            "description": "ಎಲೆಗಳ ಮೇಲೆ ಸಣ್ಣದಾದ, ಕಪ್ಪಾದ ನೀರಿನಿಂದ ನೆನೆದಂತಹ ಕಲೆಗಳನ್ನು ಉಂಟುಮಾಡುವ ಬ್ಯಾಕ್ಟೀರಿಯಾ ಸೋಂಕು, ಇದು ಎಲೆಗಳು ಉದುರಲು ಕಾರಣವಾಗಬಹುದು.",
            "symptoms": "ಹಳದಿ ವೃತ್ತದೊಂದಿಗೆ ಸಣ್ಣ ಕೋನೀಯ, ನೀರಿನಿಂದ ನೆನೆದ ಕಲೆಗಳು ಕ್ರಮೇಣ ಕಂದು/ಕಪ್ಪು ಬಣ್ಣಕ್ಕೆ ತಿರುಗುತ್ತವೆ; ಕಲೆಗಳು ಒಟ್ಟಿಗೆ ಸೇರಿ ದೊಡ್ಡದಾಗಬಹುದು.",
            "pesticide": "ಕಾಪರ್ ಹೈಡ್ರಾಕ್ಸೈಡ್ (ಕೋಸೈಡ್), ಕಾಪರ್ ಆಕ್ಸಿಕ್ಲೋರೈಡ್, ಸ್ಟ್ರೆಪ್ಟೊಮೈಸಿನ್ ಸಲ್ಫೇಟ್ (ಅನುಮೋದಿತ ಸ್ಥಳಗಳಲ್ಲಿ), ಬೋರ್ಡೋ ಮಿಶ್ರಣ",
            "pesticides": [
                {"brand": "ಕೋಸೈಡ್", "active": "ಕಾಪರ್ ಹೈಡ್ರಾಕ್ಸೈಡ್"},
                {"brand": "ಕಾಪರ್ ಆಕ್ಸಿಕ್ಲೋರೈಡ್", "active": "ಕಾಪರ್ ಆಕ್ಸಿಕ್ಲೋರೈಡ್"},
                {"brand": "ಸ್ಟ್ರೆಪ್ಟೊಮೈಸಿನ್ ಸಲ್ಫೇಟ್", "active": "ಆಂಟಿಬಯೋಟಿಕ್ (ಅನುಮೋದಿತ ಸ್ಥಳಗಳಲ್ಲಿ)"},
                {"brand": "ಬೋರ್ಡೋ ಮಿಶ್ರಣ", "active": "ಕಾಪರ್ ಸಲ್ಫೇಟ್ + ಸುಣ್ಣ"}
            ],
            "tips": [
                "ಒದ್ದೆಯಾದ ಹವಾಮಾನದಲ್ಲಿ ಪ್ರತಿ 7 ದಿನಗಳಿಗೊಮ್ಮೆ ಸಿಂಪಡಿಸಿ",
                "ಮೇಲ್ಭಾಗದ ನೀರುಣಿಸುವುದನ್ನು ತಪ್ಪಿಸಿ",
                "ಸೋಂಕಿತ ಕಸಕಡ್ಡಿಗಳನ್ನು ತೆಗೆದುಹಾಕಿ",
                "ಪ್ರಮಾಣೀಕೃತ ಬೀಜಗಳನ್ನು ಬಳಸಿ",
                "ಬೆಳೆ ಸರದಿ ಪದ್ಧತಿಯನ್ನು ಅನುಸರಿಸಿ"
            ]
        }
    },
    "Mosaic Disease": {
        "en": {
            "description": "A viral disease (often spread by aphids) causing mottled, mosaic-like discoloration and leaf distortion.",
            "symptoms": "Mottled light/dark green or yellow patches on leaves, leaf curling, stunted growth, and malformed fruit.",
            "pesticide": "Imidacloprid 17.8% SL (Confidor), Thiamethoxam 25% WG (Actara), Insecticidal soap, Neem oil (Azadirachtin) — no direct cure, control aphid vectors",
            "pesticides": [
                {"brand": "Confidor", "active": "Imidacloprid 17.8% SL"},
                {"brand": "Actara", "active": "Thiamethoxam 25% WG"},
                {"brand": "Insecticidal soap", "active": "Insecticide"},
                {"brand": "Neem oil", "active": "Azadirachtin"}
            ],
            "tips": [
                "Spray every 5–7 days",
                "Remove and destroy infected plants immediately",
                "Disinfect tools",
                "Control aphids and whiteflies"
            ]
        },
        "hi": {
            "description": "एक विषाणु जनित (वायरल) बीमारी (अक्सर एफिड्स द्वारा फैलती है) जिसके कारण पत्तियों पर चितकबरा, मोज़ेक जैसा रंग और पत्ती का विकृति रूप हो जाता है।",
            "symptoms": "पत्तियों पर हल्के/गहरे हरे या पीले रंग के चितकबरे धब्बे, पत्तियों का मुड़ना, रुका हुआ विकास और विकृत फल।",
            "pesticide": "इमिडाक्लोप्रिड 17.8% एसएल (कॉन्फिडोर), थायमेथॉक्सम 25% डब्ल्यूजी (एक्टारा), कीटनाशक साबुन, नीम का तेल (एजाडिरेक्टिन) - कोई सीधा इलाज नहीं, एफिड वाहकों को नियंत्रित करें",
            "pesticides": [
                {"brand": "कॉन्फिडोर", "active": "इमिडाक्लोप्रिड 17.8% एसएल"},
                {"brand": "एक्टारा", "active": "थायमेथॉक्सम 25% डब्ल्यूजी"},
                {"brand": "कीटनाशक साबुन", "active": "कीटनाशक"},
                {"brand": "नीम का तेल", "active": "एजाडिरेक्टिन"}
            ],
            "tips": [
                "हर 5-7 दिनों में छिड़काव करें",
                "संक्रमित पौधों को तुरंत हटाकर नष्ट कर दें",
                "उपकरणों को कीटाणुरहित करें",
                "एफिड्स और सफेद मक्खियों को नियंत्रित करें"
            ]
        },
        "kn": {
            "description": "ಒಂದು ವೈರಲ್ ರೋಗ (ಸಾಮಾನ್ಯವಾಗಿ ಗಿಡಹೇನುಗಳಿಂದ ಹರಡುತ್ತದೆ), ಇದು ಎಲೆಗಳ ಮೇಲೆ ಮಚ್ಚೆ ಮಚ್ಚೆಯಾದ ಬಣ್ಣ ಮತ್ತು ಎಲೆಗಳ ವಿರೂಪತೆಯನ್ನು ಉಂಟುಮಾಡುತ್ತದೆ.",
            "symptoms": "ಎಲೆಗಳ ಮೇಲೆ ತಿಳಿ/ಗಾಢ ಹಸಿರು ಅಥವಾ ಹಳದಿ ಬಣ್ಣದ ಮಚ್ಚೆಗಳು, ಎಲೆ ಮುದುಡುವುದು, ಕುಂಠಿತ ಬೆಳವಣಿಗೆ ಮತ್ತು ವಿರೂಪಗೊಂಡ ಹಣ್ಣುಗಳು.",
            "pesticide": "ಇಮಿಡಾಕ್ಲೋಪ್ರಿಡ್ 17.8% SL (ಕಾನ್ಫಿಡೋರ್), ಥಯಾಮೆಥಾಕ್ಸಮ್ 25% WG (ಆಕ್ಟಾರಾ), ಕೀಟನಾಶಕ ಸಾಬೂನು, ಬೇವಿನ ಎಣ್ಣೆ (ಅಜಾಡಿರಾಕ್ಟಿನ್) — ನೇರ ಚಿಕಿತ್ಸೆ ಇಲ್ಲ, ಗಿಡಹೇನು ವಾಹಕಗಳನ್ನು ನಿಯಂತ್ರಿಸಿ",
            "pesticides": [
                {"brand": "ಕಾನ್ಫಿಡೋರ್", "active": "ಇಮಿಡಾಕ್ಲೋಪ್ರಿಡ್ 17.8% SL"},
                {"brand": "ಆಕ್ಟಾರಾ", "active": "ಥಯಾಮೆಥಾಕ್ಸಮ್ 25% WG"},
                {"brand": "ಕೀಟನಾಶಕ ಸಾಬೂನು", "active": "ಕೀಟನಾಶಕ"},
                {"brand": "ಬೇವಿನ ಎಣ್ಣೆ", "active": "ಅಜಾಡಿರಾಕ್ಟಿನ್"}
            ],
            "tips": [
                "ಪ್ರತಿ 5-7 ದಿನಗಳಿಗೊಮ್ಮೆ ಸಿಂಪಡಿಸಿ",
                "ಸೋಂಕಿತ ಸಸ್ಯಗಳನ್ನು ತಕ್ಷಣವೇ ಕಿತ್ತು ನಾಶಪಡಿಸಿ",
                "ಉಪಕರಣಗಳನ್ನು ಸ್ಯಾನಿಟೈಸ್ ಮಾಡಿ",
                "ಗಿಡಹೇನುಗಳು ಮತ್ತು ಬಿಳಿ ನೊಣಗಳನ್ನು ನಿಯಂತ್ರಿಸಿ"
            ]
        }
    }
}

# Safety fallback if a predicted class isn't found in RECOMMENDATIONS
DEFAULT_RECOMMENDATION = {
    "en": {
        "description": "No detailed information available for this class yet.",
        "symptoms": "N/A",
        "pesticide": "Please consult a local agricultural extension officer for a tailored recommendation.",
        "tips": ["Isolate the affected plant.", "Take clear photos and consult a local expert."]
    },
    "hi": {
        "description": "इस श्रेणी के लिए अभी तक कोई विस्तृत जानकारी उपलब्ध नहीं है।",
        "symptoms": "लागू नहीं",
        "pesticide": "कृपया स्थानीय कृषि विस्तार अधिकारी से परामर्श करें।",
        "tips": ["प्रभावित पौधे को अलग करें।", "साफ़ तस्वीरें लें और किसी स्थानीय विशेषज्ञ से सलाह लें।"]
    },
    "kn": {
        "description": "ಈ ವರ್ಗಕ್ಕೆ ಇನ್ನೂ ವಿವರವಾದ ಮಾಹಿತಿ ಲಭ್ಯವಿಲ್ಲ.",
        "symptoms": "ಅನ್ವಯಿಸುವುದಿಲ್ಲ",
        "pesticide": "ದಯವಿಟ್ಟು ಸೂಕ್ತವಾದ ಶಿಫಾರಸಿಗಾಗಿ ಸ್ಥಳೀಯ ಕೃಷಿ ಅಧಿಕಾರಿಯನ್ನು ಸಂಪರ್ಕಿಸಿ.",
        "tips": ["ಬಾಧಿತ ಗಿಡವನ್ನು ಪ್ರತ್ಯೇಕಿಸಿ.", "ಸ್ಪಷ್ಟ ಚಿತ್ರಗಳನ್ನು ತೆಗೆದುಕೊಂಡು ಸ್ಥಳೀಯ ತಜ್ಞರನ್ನು ಸಂಪರ್ಕಿಸಿ."]
    }
}
