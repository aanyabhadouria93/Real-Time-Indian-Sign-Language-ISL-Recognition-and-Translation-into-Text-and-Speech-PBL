# Real-Time Indian Sign Language (ISL) to Text and Speech Translator

A college PBL project for **word-level Indian Sign Language (ISL)** recognition using **OpenCV**, **MediaPipe Hands**, **TensorFlow/Keras (Bidirectional LSTM)**, prediction stabilization, sentence buffering, and **Text-to-Speech** (`gTTS` on Google Colab, offline `pyttsx3` locally).

> **Scope & Accuracy Note:** This project targets **Indian Sign Language (ISL)**, not American Sign Language (ASL). Concatenating predicted words yields gloss-like English phrases rather than full grammatical ISL-to-English sentence translation.

---

## Architecture

```text
Webcam (Browser JS on Colab / OpenCV locally)
  ↓
OpenCV Frame Capture & Resize (224×224)
  ↓
MediaPipe Hands Detection (up to 2 hands, 21 landmarks each)
  ↓
Landmark & Motion Feature Extraction (wrist-relative norm + inter-frame delta = 252 dims)
  ↓
30-Frame Sliding Sequence Buffer
  ↓
Bidirectional LSTM Model (Keras Softmax)
  ↓
ISL Word Prediction (confidence ≥ 0.70 + 5-frame stability)
  ↓
Sentence Buffer (Manual Add / Clear / Deduplication)
  ↓
Text-to-Speech (gTTS MP3 on Colab / offline pyttsx3 locally)
  ↓
Audio Output
```

---

## Folder Structure & What to Add

```text
isl-translator-pbl/
├── README.md
├── .gitignore
├── ISL_Project_Colab/
│   ├── ISL_Translator_Colab.ipynb   # Sections 1–30 Google Colab notebook
│   ├── train_eval.py                # Reusable Bi-LSTM training & evaluation module
│   ├── requirements.txt             # Colab Python dependencies
│   ├── README.md
│   ├── models/                      # Auto-generated: best_isl_lstm.keras, label_map.json
│   ├── outputs/                     # Auto-generated: plots, confusion matrix, report
│   └── logs/                        # Optional Colab run logs
│
└── ISL_Local_Project/
    ├── config.py                    # Local paths, thresholds, camera index
    ├── features.py                  # MediaPipe landmark + inter-frame motion extractor
    ├── collect_data.py              # Webcam clip recorder (SPACE = record, Q = quit)
    ├── train_local.py               # Sequence builder, Bi-LSTM trainer, evaluator
    ├── run_app.py                   # Local OpenCV webcam HUD + offline pyttsx3 TTS
    ├── requirements.txt             # Local Python dependencies
    ├── README.md
    ├── dataset/
    │   ├── raw/                     # ADD HERE: Word folders with .mp4/.avi/.mov/.mkv clips
    │   └── processed/               # Auto-generated: cached isl_sequences.npz
    ├── models/                      # Auto-generated: best_isl_lstm.keras, label_map.json
    ├── outputs/                     # Auto-generated: curves, confusion matrix, report
    └── logs/                        # Optional local/TensorBoard logs
```

| Folder | Manual Input? | Contents | Used By |
| :--- | :--- | :--- | :--- |
| `ISL_Local_Project/dataset/raw/` | **Yes** (or via recorder) | Subfolders per ISL word with videos (e.g., `Hello/clip1.mp4`, `Thanks/clip1.mp4`) | `collect_data.py`, `train_local.py` |
| `ISL_Local_Project/dataset/processed/` | No (auto-generated) | `isl_sequences.npz` (`X_train`, `X_val`, `X_test`, labels, `class_names`) | `train_local.py` |
| `ISL_Local_Project/models/` | No (auto-generated) | `best_isl_lstm.keras` and `label_map.json` | `train_local.py`, `run_app.py` |
| `ISL_Local_Project/outputs/` | No (auto-generated) | `accuracy_curve.png`, `loss_curve.png`, `confusion_matrix.png`, `classification_report.txt` | `train_local.py` |
| `ISL_Local_Project/logs/` | Optional | Run logs or TensorBoard event files | Manual / optional |
| `ISL_Project_Colab/models/`, `outputs/`, `logs/` | No (auto-generated) | Checkpoints, evaluation plots, optional logs (mirrored to Drive if enabled) | `ISL_Translator_Colab.ipynb` |

---

## Dataset Sources & Links

- **Primary (Kaggle ISL Video Dataset):** [Kaggle Dataset](https://www.kaggle.com/datasets/prasadshet/indian-sign-language-video-dataset) — word-level ISL `.mp4` videos; requires uploading your own `kaggle.json` at runtime (never commit credentials to Git).
- **Alternative (AI4Bharat INCLUDE):** [GitHub Repo](https://github.com/AI4Bharat/INCLUDE) & [Hugging Face Dataset](https://huggingface.co/datasets/ai4bharat/INCLUDE) — set `DATASET_PATH` after downloading/extracting.
- **Fallback (RealSign ISL Alphabet):** [GitHub Repo](https://github.com/RealSign62/RealSign-Indian-Sign-Language-Dataset) — 26-class static fingerspelling images (separate 2D CNN fallback; do not label as 60-word ISL).
- **Reference Paper:** [Springer Chapter](https://link.springer.com/chapter/10.1007/978-981-97-6992-6_19) — Prasad Shet et al. (2024).

---

## Setup & Execution

### Option A: Google Colab (`ISL_Project_Colab/`)

1. Open [Google Colab](https://colab.research.google.com/) → **File → Upload notebook** → select `ISL_Translator_Colab.ipynb`.
2. Switch to **Runtime → Change runtime type → T4 GPU**.
3. Run the installation and configuration cells; mount Google Drive if you want persistent checkpoints.
4. Upload `kaggle.json` when prompted (or point `DATASET_PATH` to a pre-extracted folder).
5. Run preprocessing, training, evaluation, and the interactive webcam UI cell; allow browser camera permissions when prompted.

### Option B: Local Desktop (`ISL_Local_Project/`)

```bash
cd ISL_Local_Project
python -m venv .venv

# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

1. **Collect or place videos:** `python collect_data.py` (or copy `.mp4`/`.avi`/`.mov`/`.mkv` clips into `dataset/raw/<word_name>/`).
2. **Train and evaluate:** `python train_local.py`
3. **Run real-time webcam translation:** `python run_app.py` (`A` = add word, `C` = clear, `S` = speak offline via `pyttsx3`, `Q` = quit).

---

## Defaults & Troubleshooting

- **Defaults (`config.py`):** `SEQUENCE_LENGTH = 30`, `FEATURE_DIM = 252`, `IMAGE_SIZE = 224`, `CONFIDENCE_THRESHOLD = 0.70`, `STABILITY_FRAMES = 5`, `CAMERA_INDEX = 0`.
- **Colab webcam blocked:** Allow camera permissions for `colab.research.google.com`.
- **Local webcam fails:** Try `CAMERA_INDEX = 1` in `config.py` and close apps locking the camera.
- **Missing videos:** Confirm clips exist under `dataset/raw/<word_name>/`.
- **Linux offline TTS error:** Install `espeak` (`sudo apt-get install espeak`).
