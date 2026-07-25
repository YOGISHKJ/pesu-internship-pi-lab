# Pumpkin Leaf Disease Detection & Pesticide Recommendation
### (with Knowledge Distillation)

A complete pipeline that:
1. Trains a **teacher** model (ResNet50) on a pumpkin leaf disease dataset.
2. **Distills** that knowledge into a small, fast **student** CNN.
3. Serves the student model through a **Flask web app** where users upload
   a leaf photo and get a disease diagnosis + pesticide/treatment recommendation.

---

## 1. Project structure

```
pumpkin-disease-app/
├── config.py                 # paths, hyperparameters, class names, pesticide knowledge base
├── dataset.py                 # ImageFolder loading + train/val/test split
├── models.py                  # TeacherModel (ResNet50) + StudentModel (small CNN)
├── train_teacher.py            # Step 1: train the teacher
├── train_distillation.py       # Step 2: distill teacher -> student
├── app.py                      # Flask web app (uses the distilled student model)
├── requirements.txt
├── templates/
│   ├── index.html              # upload page
│   └── result.html             # diagnosis + recommendation page
├── static/
│   ├── css/style.css
│   └── uploads/                # uploaded images get saved here at runtime
├── model/                      # trained weights get saved here
│   ├── teacher.pth             (created after step 1)
│   └── student.pth             (created after step 2)
└── dataset/                    # <-- YOU add this (see Step 2 below)
    ├── Bacterial_Leaf_Spot/
    ├── Downy_Mildew/
    ├── Healthy/
    ├── Mosaic_Virus/
    └── Powdery_Mildew/
```

---

## 2. Get the dataset

Download a **"Pumpkin Leaf Disease Dataset"** from Kaggle (search that exact
phrase on kaggle.com — there are a couple of public versions with classes
like Healthy, Downy Mildew, Powdery Mildew, Bacterial Leaf Spot, Mosaic
Virus, etc.).

1. Download and unzip it.
2. Place/rename the class subfolders so they sit directly under
   `dataset/`, like:

   ```
   dataset/
     Healthy/
       img001.jpg
       img002.jpg
       ...
     Downy_Mildew/
       ...
     Powdery_Mildew/
       ...
     Bacterial_Leaf_Spot/
       ...
     Mosaic_Virus/
       ...
   ```

3. **Important:** open `config.py` and edit `CLASS_NAMES` so it **exactly
   matches your folder names**, sorted alphabetically (that's the order
   `torchvision.datasets.ImageFolder` uses to assign label indices). If your
   downloaded dataset uses different class names (e.g. just 3 classes, or
   different spelling), update both `CLASS_NAMES` and the `RECOMMENDATIONS`
   dictionary keys in `config.py` to match.

If you don't have a GPU, training will still work on CPU — it'll just be
slower (expect ~10-30x longer per epoch depending on dataset size).

---

## 3. Installation

```bash
# 1. Create and activate a virtual environment (recommended)
python -m venv venv
source venv/bin/activate          # on Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt
```

If you have an NVIDIA GPU and want CUDA acceleration, install the matching
PyTorch build from https://pytorch.org/get-started/locally/ instead of the
plain `torch` in requirements.txt (the installer there gives you the exact
pip command for your CUDA version).

---

## 4. Train the teacher model

```bash
python train_teacher.py
```

What this does:
- Loads `dataset/` via `ImageFolder`, splits 70% train / 15% val / 15% test.
- Fine-tunes a **pretrained ResNet50** for `TEACHER_EPOCHS` (default 15) epochs.
- Saves the best checkpoint (by validation accuracy) to `model/teacher.pth`.
- Prints final test accuracy at the end.

Expect this to take from a few minutes (small dataset + GPU) to an hour+
(large dataset + CPU only).

---

## 5. Distill the teacher into the student

```bash
python train_distillation.py
```

What this does:
- Loads the trained teacher from `model/teacher.pth` (frozen, used only to
  produce "soft label" predictions).
- Trains the small `StudentModel` (a custom 5-block CNN, ~1-2M params vs.
  ResNet50's ~25M) using the **knowledge distillation loss**:

  ```
  L = alpha * T² * KL(softmax(student/T) || softmax(teacher/T))
      + (1 - alpha) * CrossEntropy(student, true_label)
  ```

  where `T` (temperature) and `alpha` are set in `config.py`
  (`DISTILL_TEMPERATURE = 4.0`, `DISTILL_ALPHA = 0.7` by default).
- Saves the best student checkpoint to `model/student.pth`.
- Prints final test accuracy for both student and teacher so you can compare
  how much accuracy (if any) was lost by compressing the model.

This is the model the **web app actually uses** — it's small enough for
fast CPU inference, which matters for a responsive web UI.

---

## 6. Run the web app

```bash
python app.py
```

Then open **http://127.0.0.1:5000** in your browser.

- Upload a pumpkin leaf photo (PNG/JPG/JPEG/WEBP, up to 8MB).
- Click **"Diagnose this leaf"**.
- You'll see: the predicted disease, confidence %, a description/symptoms,
  the recommended pesticide or treatment, care tips, and a full confidence
  breakdown across all classes.

---

## 7. Customizing the pesticide recommendations

Open `config.py` and edit the `RECOMMENDATIONS` dictionary. Each key must
match a class name in `CLASS_NAMES` exactly. Each value is a dict with:

```python
"Downy_Mildew": {
    "description": "...",
    "symptoms": "...",
    "pesticide": "...",
    "tips": ["...", "...", "..."],
},
```

Add, remove, or edit entries to match your local agricultural extension
guidance — the values shipped here are general-purpose examples and should
be verified against your region's approved pesticide list before real-world
use.

---

## 8. Notes, caveats & next steps

- **This is a decision-support tool, not a substitute for an agronomist.**
  For real crop-protection decisions, confirm any pesticide recommendation
  with a local agricultural extension office, since approved products and
  application rates vary by country/region and by the exact pathogen strain.
- **Dataset quality matters most.** If accuracy is low, check for class
  imbalance (some diseases may have far fewer images) and consider adding
  `class_weights` to the loss function, or gathering more images for
  underrepresented classes.
- **Tuning distillation:** if the student's accuracy is far below the
  teacher's, try increasing `DISTILL_EPOCHS`, lowering `DISTILL_LR`, or
  adjusting `DISTILL_TEMPERATURE` (try values between 2 and 8) and
  `DISTILL_ALPHA` (try between 0.3 and 0.9).
- **Deployment:** `app.run(debug=True)` is for local development only. For
  production, run behind a proper WSGI server (e.g. `gunicorn app:app`)
  and turn `debug=False`.
- **Model size check:** run `python models.py` standalone to print parameter
  counts for both teacher and student, confirming the compression ratio.
