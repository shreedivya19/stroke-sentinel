# Stroke Sentinel

Stroke Sentinel

AI-Based Early Stroke Risk Detection Using Face and Speech Patterns

🌐 Live Demo: https://stroke-sentinel.onrender.com

💻 Source Code: Available in this repository.

Project Overview

Stroke Sentinel is an AI-assisted experimental screening prototype that explores facial asymmetry, speech patterns and word recall through longitudinal personal baseline monitoring.

It combines computer vision, speech processing and machine learning techniques to investigate changes in individual facial and speech characteristics over time.

Note: This is a research prototype, not a clinically validated stroke detection or prediction system.
**Stroke Sentinel: AI-Based Early Stroke Risk Detection Using Face and Speech Patterns** is an open educational prototype for collecting repeatable face, speech and word-recall check-ins and comparing features with a personal history. It is **not a medical device, stroke detector, TIA detector, or validated pre-stroke predictor**. The numeric score is a deviation heuristic, not a probability of stroke. It must not be used to reassure someone that they are safe.

> **Emergency rule:** Sudden face drooping, arm weakness, slurred/difficult speech, sudden vision loss, severe dizziness, confusion or other sudden neurological symptoms require emergency assessment. Stop using the app and call your local emergency number immediately (112 in India). Do not wait for a check-in or an app result.

## Implemented now

- Mobile-first vanilla HTML/CSS/JS interface, theme toggle, language selector, consent gate, guest ID, PWA manifest/service worker.
- Browser-side MediaPipe FaceLandmarker integration (468 landmark model when CDN/model load succeeds); computes approximate symmetry, eye aspect ratio, mouth angle and region asymmetry summaries. Raw face video is not uploaded.
- Microphone recording and upload; optional lazy-loaded librosa MFCC, Whisper transcription and Parselmouth pitch extraction. Audio temp files are removed in a `finally` block. Typed recall fallback works without Whisper.
- Flask API, SQLite schema/migrations, profile storage, history, JSON export and deletion endpoint.
- Personal z-score fallback with a standard-deviation floor and a baseline gate. Profile factors are retained as context but do not independently trigger alerts.
- Separate TensorFlow CNN, PyTorch LSTM and attention-fusion model definitions; dataset-driven training/evaluation entry points; optional SHAP explainer.
- Pytest coverage for core geometry, baseline/z-score logic and API routes.

## Important clinical and scientific limitations

The project concept is motivated by research into facial movement analysis, FAST-style assessments and multimodal signals. RMIT University has publicised AI research involving facial expression/movement analysis in stroke contexts. MediaPipe landmarks and MFCCs are established technical tools, but their use here does **not** establish clinical validity. MFCCs describe acoustic characteristics; they are not guaranteed to work equally across languages, ages, accents or recording conditions. A claim that a specific IEEE 2025 paper demonstrates a particular result, that FAST.AI is restricted to paramedics, or that this prototype outperforms feature concatenation needs a verifiable primary citation before publication. The current fusion module is an architecture stub, not an empirically validated reduction in false alerts.

TIA symptoms can be temporary and still require urgent medical evaluation. A baseline-tracking web app cannot reliably identify TIAs, predict future strokes, or catch all subtle warning signs. A 7-session baseline is an engineering choice, not a medically established schedule. Consult a qualified clinician about stroke risk factors and appropriate prevention.

## Architecture

```mermaid
flowchart TD
  U[User / consent] --> UI[Vanilla JS PWA]
  UI --> FM[MediaPipe FaceLandmarker in browser]
  FM --> FV[Face feature vector + region summaries]
  UI --> MIC[Microphone recording]
  MIC --> API[Flask API]
  FV --> API
  API --> SP[Speech pipeline: librosa / Whisper / spaCy / Parselmouth optional]
  API --> DB[(SQLite local server store)]
  DB --> Z[Personal z-score baseline fallback]
  DB --> L[LSTM trend model - future trained use]
  SP --> CNN[TensorFlow face/speech CNN - future trained use]
  CNN --> F[PyTorch attention fusion - future trained use]
  Z --> R[Result + disclaimer + JSON report]
  L --> R
  F --> R
```

## Project layout

```text
app/                 Flask app, API, services, templates, static PWA
model/               face_cnn.py, speech_cnn.py, lstm.py, fusion.py, zscore.py, explain.py
train.py             labelled CSV training entry point
evaluate.py          checkpoint evaluation
predict.py           personal-baseline fallback CLI
tests/               pytest suite
migrations/          initial SQLite schema
Dockerfile           Python 3.11 + ffmpeg
gunicorn.conf.py     low-memory server configuration
render.yaml          Render blueprint
```

## Setup (Python 3.11 recommended)

```bash
cd stroke-sentinel
python3.11 -m venv .venv
source .venv/bin/activate       # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
cp .env.example .env
python -m flask --app 'app:create_app()' run --debug
```

Open `http://127.0.0.1:5000`. Camera and microphone permissions require localhost or HTTPS. If the MediaPipe CDN/model is unavailable, the app continues without face features. Without optional audio libraries, typed recall still works and the speech pipeline reports limited extraction rather than inventing features.

## Optional ML dependencies

Install only if your environment supports them. They are intentionally not in the default requirements because TensorFlow, PyTorch, MediaPipe and Whisper are large and may exceed free hosting memory.

```bash
pip install librosa openai-whisper praat-parselmouth spacy shap
python -m spacy download en_core_web_sm
# Install TensorFlow and PyTorch builds appropriate to your OS / CPU / accelerator.
```

`WHISPER_MODEL=tiny` is the default. `base` can be selected with an environment variable, but needs more RAM and CPU. On Render's free 512 MB memory tier, Whisper and the other ML stacks may fail or be killed. For deployment, keep transcription disabled or use an external inference service with appropriate privacy/security controls. Do not upload identifiable voice data to an external service without informed consent.

## API

- `POST /api/face` — JSON face feature summary (browser sends features, not video).
- `POST /api/speech` — multipart `audio` plus optional `language`.
- `POST /api/recall` — multipart audio or `typed_words`.
- `POST /api/result` — JSON `{face, speech, recall}`; persists session and returns score/disclaimer.
- `POST /api/profile` — profile JSON.
- `GET /api/history` — session history.
- `GET /api/report` — exportable JSON clinician discussion aid (not a clinical report).
- `DELETE /api/me` — delete all records for the supplied `X-User-ID`.

For local guest mode the client creates a random browser ID. This is not authentication and is not safe for a multi-user public deployment. Add Firebase Authentication or another production identity provider before exposing user data publicly.

## Storage adapters

SQLite is the only implemented and tested persistence adapter. `.env.example` reserves `STORAGE_BACKEND`, `MONGODB_URI` and `FIREBASE_CREDENTIALS`, but Firebase Auth/Firestore and MongoDB adapters are **not implemented yet**; changing the environment variable does not switch storage. Add a repository interface and provider-specific security rules before claiming cloud sync. SQLite on Render's ephemeral filesystem is not durable across service replacement/redeploy; use a persistent disk or implement managed cloud storage.

## Training with your labelled dataset

Do not train on synthetic or self-labelled data. Obtain consented, representative, appropriately de-identified data with clinician-adjudicated labels and subject-level separation (the same person must not leak across train/validation/test). The starter training script accepts a CSV with:

- `label`: integer `0` or `1` (clearly define the clinically adjudicated target and time horizon).
- `face_0` ... `face_31`: 32 numeric face features.
- `speech_0` ... `speech_12`: 13 numeric MFCC summary features.

```bash
python train.py --csv /path/to/labelled_sessions.csv --out checkpoints
python evaluate.py --csv /path/to/heldout_sessions.csv --model checkpoints/face_cnn.keras --prefix face
```

The script creates stratified 60/20/20 train/validation/test splits and reports AUC, sensitivity and specificity. For a real longitudinal dataset, replace random row splitting with subject-wise and time-aware splitting before reporting results. The starter script trains face and speech CNNs independently; LSTM/fusion integration and clinically meaningful threshold calibration remain future work. No trained weights or accuracy values are bundled. Until valid checkpoints exist, the UI explicitly identifies the scorer as **Personal z-score fallback**.

## Tests

```bash
pytest -q
```

## Docker / Render

```bash
docker build -t stroke-sentinel .
docker run --rm -p 10000:10000 --env-file .env stroke-sentinel
```

Deploy the repository to Render using `render.yaml`. The Docker image includes ffmpeg and uses Python 3.11 + Gunicorn. Free Render services have a 512 MB memory limit and ephemeral storage constraints; this app's optional ML stack is too heavy for that tier without substantial trimming or remote inference. Do not deploy with debug mode or the default development secret. Configure HTTPS, a strong secret, durable storage, rate limiting, authentication, backups, retention policy and a privacy notice before any real users.

## Monitoring schedule shown in the product

- Weeks 1–2: daily sessions; target at least 7 valid sessions to establish an initial personal reference.
- Weeks 3–12: weekly check-ins.
- Months 4–6 and onward: weekly ongoing check-ins.

The current interface records session history and shows progress toward seven sessions. It does not yet implement a true calendar scheduler, email reminders, or robust 10-week chart visualisations. Browser notification support is a one-time permission/demo notification, not a scheduled reminder. Offline asset caching is provided, but IndexedDB session queueing and background sync are not implemented yet.

## Exactly what you must supply / decide

1. A properly labelled, consented, de-identified dataset with the feature columns above, documented labels, subject IDs for leakage-safe splitting, and clinical oversight. Do not represent the model as a pre-stroke/TIA detector without prospective clinical validation and regulatory review.
2. Firebase service credentials and Auth/Firestore security rules **only if** you want to implement Firebase; or MongoDB connection details and access controls **only if** you want MongoDB. The current build uses SQLite only.
3. Primary references/DOIs for the RMIT, FAST/MDL and IEEE 2025 claims you want included in a formal academic literature review.
4. A supported list of animal words for each language if recall scoring should validate category membership. Current typed recall counts unique tokens and does not verify whether every token is an animal.
5. A clinical governance plan: clinician review, intended-use definition, emergency escalation wording, privacy/retention policy and appropriate regulatory assessment.

## Known limitations / next engineering steps

- No clinical diagnosis or validated risk probability; baseline deviations can arise from lighting, fatigue, illness, language, microphone quality or ordinary variation.
- MediaPipe is loaded from a CDN; the face feature calculation is an approximate engineering proxy, not validated facial palsy measurement. The UI currently does not show a calibrated clinical heatmap.
- Speech extraction is optional/lazy; spaCy fluency scoring, robust pause segmentation, true articulation rate and multilingual recall lexicons need further implementation and validation. Current `speech_rate` field is duration-derived placeholder and must not be interpreted as words/minute.
- CNNs are starter architectures; LSTM/fusion/SHAP are definitions only and not wired into the live result path. No trained weights are included.
- Profile collection UI, Firebase Auth, MongoDB adapter, IndexedDB queue/sync, email reminders, PDF export, chart visualisations and 10-week comparisons are not yet implemented. API profile storage and JSON report are implemented.
- The browser guest ID is not authentication; server-side authorization and production hardening are mandatory.
