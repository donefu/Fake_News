# Fake News Detection System - End-to-End ML with Transformer Experiment

An end-to-end fake news detection web app that lets users check articles by entering `title + text` directly or by pasting a news URL. The system combines a Machine Learning model, URL crawling, a FastAPI backend, a React frontend, model evaluation reports, and an optional claim-level fact-check pipeline using Wikipedia/Gemini when configured.

This project focuses on building a practical ML system, not just a model-training script. It covers the full stack: data processing, model training, evaluation, API deployment, frontend integration, URL-based prediction, Dockerized services, and clear documentation of model limitations.

## Highlights

- End-to-end ML application, not just a notebook or standalone script.
- Fake news checks via both raw text and news article URLs.
- Full training pipeline, evaluation reports, backend API, frontend UI, and Docker Compose setup.
- Multiple baseline comparisons: `DummyClassifier`, `TF-IDF + Logistic Regression`, `TF-IDF + LinearSVC`.
- Production backend uses a lightweight sklearn model for easy demos; transformers are kept as an optional extension path.
- Separates `real/fake` classification from claim-level fact-checking.
- Clearly documents dataset bias limits and uncalibrated LinearSVC scores.

## Demo

### Text Prediction

![Text prediction demo](assets/demo-text.png)

### URL Prediction Flow

![URL prediction demo](assets/demo-url.png)

### Fact-check Flow

![Fact-check demo](assets/demo-factcheck.png)

> Note: The fact-check UI shows full claim-level verification when `GEMINI_API_KEY` is set in `.env`. Without a key, the classifier still runs and returns a warning that the Gemini step was skipped.

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/vinhnh11/Fake_news.git
cd Fake_new
```

### 2. Create the environment file

Windows PowerShell:

```powershell
copy .env.example .env
```

macOS/Linux:

```bash
cp .env.example .env
```

To enable Gemini fact-checking, add your key to `.env`:

```env
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-2.5-flash
```

### 3. Run with Docker Compose

```bash
docker compose up --build
```

Open:

```text
Frontend:     http://localhost:5173
Backend docs: http://localhost:8000/docs
```

If you just cloned the repo and there is no model under `backend/models/`, train the main model first using the **Retrain the Main Model** section below.

## Tech Stack

| Layer | Technology |
| --- | --- |
| Frontend | React, Vite, Axios, CSS |
| Backend | FastAPI, Pydantic, Uvicorn |
| Machine Learning | scikit-learn, TF-IDF, LinearSVC, Logistic Regression |
| Deep Learning Experiment | Hugging Face Transformers, PyTorch, DistilRoBERTa |
| Crawling | Crawl4AI |
| Optional fact-check | Gemini API, Wikipedia API |
| DevOps | Docker, Docker Compose |
| Testing | Python unittest, frontend build check |

## Architecture Overview

```text
User
  |
  | enters text or a news URL
  v
React Frontend
  |
  | calls REST API
  v
FastAPI Backend
  |
  |-- URL crawler: extract article content
  |-- ML predictor: classify real/fake
  |-- Fact-check pipeline: verify claims with Wikipedia + Gemini
  v
Prediction result / fact-check report
```

Main components:

- `frontend/`: React UI for text prediction, URL prediction, and fact-check reports.
- `backend/`: FastAPI service for validation, crawling, model inference, and fact-check orchestration.
- `training/`: Main sklearn training script and optional transformer pipeline.
- `data/`: Local dataset location.
- `reports/`: Metrics, model summary, and confusion matrix.
- `artifacts/`: Transformer training outputs.
- `docker-compose.yml`: Multi-service local setup.

## Main Features

- Classify articles as `real` or `fake` from `title + text`.
- Accept a news URL, crawl the content, and run it through the classifier.
- Show confidence, fake/real scores, model metadata, and warnings about uncalibrated scores.
- Optional claim-level fact-checking with Gemini and Wikipedia evidence.
- Swagger UI for reviewing and testing the API.
- Training pipeline and model evaluation reports.
- Backend tests for schemas, URL validation, and fact-check logic.

## Project Structure

```text
project-root/
  backend/
    api/              API routes
    crawler/          Extract content from URLs
    fact_checker/     Claim extraction and claim verification
    ml/               Load model and predict
    models/           Local model artifacts
    schemas/          Pydantic schemas
    tests/            Unit tests

  frontend/
    src/              React app and components
    package.json      Frontend dependencies

  training/
    train.py          Main sklearn training pipeline
    train_transformer.py
                      Optional DistilRoBERTa fine-tuning pipeline

  data/               Local dataset
  reports/            Model metrics and reports
  artifacts/          Deep learning outputs
```

## Machine Learning Pipeline

The main backend model is trained by:

```text
training/train.py
```

Training flow:

1. Load `data/Fake.csv` and `data/True.csv`.
2. Label rows as `fake` and `real`.
3. Audit the dataset: missing values, label distribution, text length, and duplicate rows.
4. Split train/test with a stratified split.
5. Compare multiple baselines:
   - `DummyClassifier`
   - `TF-IDF + Logistic Regression`
   - `TF-IDF + LinearSVC`
6. Select the best model by F1-score.
7. Save model artifacts for the backend.
8. Export metrics and a confusion matrix.

## Model Performance

The current backend model uses `TF-IDF + LinearSVC`.

| Metric | Value |
| --- | ---: |
| Dataset size | 44,898 |
| Train size | 35,918 |
| Test size | 8,980 |
| Accuracy | 0.9963 |
| Precision | 0.9960 |
| Recall | 0.9970 |
| F1-score | 0.9965 |

Reports:

```text
reports/model_metrics.json
reports/model_summary.txt
reports/confusion_matrix.svg
```

> Note: Results on the `Fake.csv`/`True.csv` dataset are very high, but this dataset may contain source, topic, or writing-style differences between real and fake news. Treat this project as an academic/demo end-to-end ML system, not a production fact-checking tool.

## Transformer Experiment

Besides the main sklearn model, the project includes a transformer fine-tuning pipeline:

```text
training/train_transformer.py
```

This pipeline uses Hugging Face Transformers to fine-tune a sequence classification model, defaulting to `distilroberta-base`.

Run a smoke test:

```bash
pip install -r training/requirements-transformer.txt
python training/train_transformer.py --sample-size 2000 --epochs 1
```

Output:

```text
artifacts/deep_distilroberta/
artifacts/deep_metrics.json
```

The backend uses the sklearn model because it is lighter, faster to run locally, and better suited for demos. The transformer pipeline is kept as an experimental and extensible path.

## Backend API

The backend is built with FastAPI.

Main endpoints:

- `GET /health`: check server status.
- `GET /api/v1/model-info`: view model status and metrics.
- `POST /api/v1/predict`: predict from text or URL.
- `POST /api/v1/check`: classifier result plus claim-level fact-check when Gemini is available.
- `GET /docs`: Swagger UI.

Predict from text:

```bash
curl -X POST "http://localhost:8000/api/v1/predict" \
  -H "Content-Type: application/json" \
  -d "{\"title\":\"Example title\",\"text\":\"Example article content\"}"
```

Predict from URL:

```bash
curl -X POST "http://localhost:8000/api/v1/predict" \
  -H "Content-Type: application/json" \
  -d "{\"url\":\"https://example.com/article\"}"
```

## Run Locally Without Docker

### Backend

```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload
```

Backend:

```text
http://localhost:8000
http://localhost:8000/docs
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Frontend:

```text
http://localhost:5173
```

## Retrain the Main Model

Place the dataset at:

```text
data/Fake.csv
data/True.csv
```

Run training:

```bash
pip install -r training/requirements.txt
python training/train.py --output-dir backend/models
```

Artifacts created:

```text
backend/models/fake_news_model.pkl
backend/models/preprocessor.pkl
backend/models/metrics.json
reports/model_metrics.json
reports/model_summary.txt
reports/confusion_matrix.svg
```

## URL Crawling and Fact-check

URL prediction requires Crawl4AI:

```bash
docker run -p 11235:11235 unclecode/crawl4ai:latest
```

Environment variables:

```env
CRAWL4AI_BASE_URL=http://localhost:11235
GEMINI_API_KEY=
GEMINI_MODEL=gemini-2.5-flash
```

If `GEMINI_API_KEY` is empty, the ML classifier still works. Claim-level fact-checking requires a Gemini API key.

## Testing

Backend tests:

```bash
python -m unittest discover -s backend/tests
```

Frontend build check:

```bash
cd frontend
npm run build
```

## Technical Notes

- The backend uses lazy model loading so the API can still start when the model is missing.
- Inputs are validated with Pydantic schemas.
- The API includes a basic in-memory rate limit for the MVP.
- URL inference is separated from text inference.
- Classification is separated from claim-level fact-checking.
- Model reports are saved as artifacts so reviewers can evaluate results quickly without reading only logs.

## Current Limitations

- The dataset may contain bias by source, topic, or writing style, so the high metrics should not be overclaimed.
- `LinearSVC` does not return calibrated probabilities; displayed scores are normalized decision scores.
- URL crawling depends on page structure, anti-crawler mechanisms, and the Crawl4AI service.
- Gemini fact-checking depends on API availability and the quality of retrieved evidence.
- This project is suited for demonstrating end-to-end ML system building, not as a production news verification product.
