# ISL Real-Time Translator — Fully Local Desktop Project

Everything runs locally on your laptop (no Google Colab, no cloud webcam bridge, offline TTS via `pyttsx3`).

## Setup
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## Workflow
1. **Collect local videos** (or copy your dataset videos into `dataset/raw/<word_name>/*.mp4`):
   ```bash
   python collect_data.py
   ```
2. **Train & evaluate the Bi-LSTM model locally**:
   ```bash
   python train_local.py
   ```
3. **Run real-time webcam translation + offline speech**:
   ```bash
   python run_app.py
   ```
   - `A` — Add current stable word
   - `C` — Clear sentence
   - `S` — Speak sentence offline (`pyttsx3`)
   - `Q` — Quit
