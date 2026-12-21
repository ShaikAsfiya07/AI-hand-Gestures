# AI Hand Gestures (A–Z) — OpenCV + TensorFlow 300×300 CNN

A real-time hand gesture recognition system built with **Python**, **OpenCV**, **MediaPipe** (hand region detection), and **TensorFlow/Keras** (CNN image classifier).

## How It Works
1. The webcam continuously captures live video frames.
2. Each frame is processed with MediaPipe + OpenCV to detect the hand region.
3. The detected hand region is cropped and resized onto a **300×300 pixel** white canvas (preserving aspect ratio).
4. The preprocessed **300×300** hand image is fed into the trained **TensorFlow/Keras CNN** (`model/gesture_model.h5`).
5. The predicted gesture label (**A–Z**) and confidence are displayed in real time on the webcam window (+ live spelling bar).

> **Note:** On first run (before training your model), `run_webcam.py` automatically uses built-in geometric A–Z starter rules so you can test right away. Collect images and train for full TensorFlow CNN recognition.

## Project Files
- `config.py` — Shared settings (`IMG_SIZE = 300`, `CROP_OFFSET = 20`, labels `A`–`Z`, paths).
- `hand_utils.py` — Hand detection, `300×300` white-canvas preprocessing, TensorFlow CNN inference, geometric starter rules, and drawing helpers.
- `collect_data.py` — Captures and saves preprocessed `300×300` hand images to `data/images/<LETTER>/`.
- `train_model.py` — Trains a lightweight TensorFlow/Keras CNN on the `300×300` images and saves `model/gesture_model.h5` and `model/labels.txt`.
- `run_webcam.py` — Real-time webcam recognition with `300×300` preview window and live spelling bar.
- `app.py` — Optional Streamlit browser app showing the detected hand, the `300×300` preprocessed input image, and Top 3 predictions.
- `requirements.txt` — Desktop dependencies (`opencv-python`, `mediapipe==0.10.21`, `protobuf==4.25.3`, `numpy==1.26.4`, `tensorflow-cpu==2.15.1`).
- `requirements-web.txt` — Optional Streamlit web app dependencies.
- `setup.bat` / `run.bat` — One-click Windows setup and launcher menu.

---

## Quick Start (Windows)

### Option 1 — Double-Click Launchers
1. Double-click **`setup.bat`** (once — creates Python 3.10 `.venv` and installs dependencies using your already-cached downloads).
2. Double-click **`run.bat`** and choose:
   - **`1`** — Live Webcam Recognition (`300×300` + TensorFlow CNN)
   - **`2`** — Collect `300×300` Hand Images (**A–Z**)
   - **`3`** — Train TensorFlow CNN Model (**A–Z**)
   - **`4`** — Launch Streamlit Web App

### Option 2 — PowerShell Commands
```powershell
cd "C:\Users\asfiy\.gemini\antigravity\scratch\AI hand gestures"
& "$env:LOCALAPPDATA\Programs\Python\Python310\python.exe" -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install --default-timeout=120 --resume-retries 15 -r requirements.txt
```

1. **Collect `300×300` images** (focus camera window: `A`–`Z` letter, `TAB` next needed, `ENTER` save 1, `SPACE` auto-save, `ESC` quit):
   ```powershell
   python collect_data.py
   ```
2. **Train the TensorFlow CNN**:
   ```powershell
   python train_model.py
   ```
   *(Optional: `python train_model.py --epochs 15 --batch-size 16`)*
3. **Run live recognition** (`ENTER` add letter, `SPACE` space, `BACKSPACE` delete, `0` clear, `Q`/`ESC` quit):
   ```powershell
   python run_webcam.py
   ```
4. **Optional — run the Streamlit web app**:
   ```powershell
   pip install -r requirements-web.txt
   streamlit run app.py
   ```

> **Note on ASL letters J & Z:** In standard ASL, J and Z are motion gestures drawn in the air. Capture their signature static pose when collecting images.
